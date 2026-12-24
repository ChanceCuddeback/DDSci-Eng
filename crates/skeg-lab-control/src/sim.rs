//! Discretization and simulation of linear systems.

use skeg_lab_core::linalg::{eigenvalues, expm};
use skeg_lab_core::{C64, Error, Mat, MatRef, Result};

use crate::StateSpace;
use crate::lyapunov::dlyap;

/// Discrete-time model `x_{k+1} = A x_k + B u_k`, `y_k = C x_k + D u_k`.
#[derive(Clone, Debug)]
pub struct Discrete {
    /// State transition matrix `A_d`, `n × n`.
    pub a: Mat,
    /// Input matrix `B_d`, `n × q`.
    pub b: Mat,
    /// Output matrix (unchanged by discretization), `p × n`.
    pub c: Mat,
    /// Feedthrough matrix (unchanged by discretization), `p × q`.
    pub d: Mat,
    /// Sample period.
    pub dt: f64,
}

impl Discrete {
    /// Build and dimension-check a model: `A: n×n`, `B: n×q`, `C: p×n`, `D: p×q`,
    /// sampled every `dt`.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] if the shapes are inconsistent.
    pub fn new(a: Mat, b: Mat, c: Mat, d: Mat, dt: f64) -> Result<Self> {
        let StateSpace { a, b, c, d } = StateSpace::new(a, b, c, d)?;
        Ok(Self { a, b, c, d, dt })
    }

    /// State dimension `n`.
    pub fn n_states(&self) -> usize {
        self.a.nrows()
    }

    /// Input dimension `q`.
    pub fn n_inputs(&self) -> usize {
        self.b.ncols()
    }

    /// Output dimension `p`.
    pub fn n_outputs(&self) -> usize {
        self.c.nrows()
    }

    /// Eigenvalues of `A`, sorted by real part.
    ///
    /// # Errors
    ///
    /// [`Error::Eigen`] if the eigenvalue solver fails.
    pub fn poles(&self) -> Result<Vec<C64>> {
        eigenvalues(self.a.as_ref())
    }

    /// Asymptotically stable: all poles strictly inside the unit circle.
    ///
    /// # Errors
    ///
    /// [`Error::Eigen`] if the eigenvalue solver fails.
    pub fn is_stable(&self) -> Result<bool> {
        Ok(self.poles()?.iter().all(|l| l.norm() < 1.0))
    }

    /// Run the difference equations from `x0` for the inputs `u` (`q × N`,
    /// column `k` is `u_k`), like MATLAB's `lsim` on a discrete model.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] if `u` or `x0` do not match the model.
    pub fn simulate(&self, u: MatRef<'_>, x0: &[f64]) -> Result<LsimResult> {
        let (n, q, p) = (self.n_states(), self.n_inputs(), self.n_outputs());
        if u.nrows() != q {
            return Err(Error::Dimension(format!(
                "simulate: u has {} rows, system has {q} inputs",
                u.nrows()
            )));
        }
        if x0.len() != n {
            return Err(Error::Dimension(format!(
                "simulate: x0 has length {}, expected {n}",
                x0.len()
            )));
        }
        // Plain loops over row-major copies of the matrices: for the small models
        // simulated over many samples here, per-step matrix products spend most
        // of their time allocating.
        let row_major = |m: &Mat| -> Vec<f64> {
            (0..m.nrows())
                .flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)]))
                .collect()
        };
        let (a, b, c, d) = (
            row_major(&self.a),
            row_major(&self.b),
            row_major(&self.c),
            row_major(&self.d),
        );
        // Row `i` of a row-major matrix with `v.len()` columns, dotted with `v`.
        let dot = |m: &[f64], i: usize, v: &[f64]| -> f64 {
            m[i * v.len()..(i + 1) * v.len()]
                .iter()
                .zip(v)
                .map(|(mij, vj)| mij * vj)
                .sum()
        };
        let steps = u.ncols();
        let mut x = Mat::zeros(n, steps);
        let mut y = Mat::zeros(p, steps);
        let mut xk = x0.to_vec();
        let mut next = vec![0.0; n];
        let mut uk = vec![0.0; q];
        for k in 0..steps {
            for (j, v) in uk.iter_mut().enumerate() {
                *v = u[(j, k)];
            }
            for (i, &v) in xk.iter().enumerate() {
                x[(i, k)] = v;
            }
            for i in 0..p {
                y[(i, k)] = dot(&c, i, &xk) + dot(&d, i, &uk);
            }
            for (i, v) in next.iter_mut().enumerate() {
                *v = dot(&a, i, &xk) + dot(&b, i, &uk);
            }
            std::mem::swap(&mut xk, &mut next);
        }
        Ok(LsimResult { y, x })
    }

    /// The first `n` Markov parameters `[D, CB, CAB, CA²B, …]` (each `p × q`):
    /// the response to a unit pulse in each input, Eq. 9.39. Column `j` of entry
    /// `k` is output `y_k` after a pulse in input `j`, as MATLAB's `impulse`
    /// reports for discrete models.
    pub fn markov(&self, n: usize) -> Vec<Mat> {
        let mut out = Vec::with_capacity(n);
        let mut ak_b = self.b.clone();
        for k in 0..n {
            if k == 0 {
                out.push(self.d.clone());
            } else {
                out.push(&self.c * &ak_b);
                ak_b = &self.a * &ak_b;
            }
        }
        out
    }

    /// Adjoint system `(Aᵀ, Cᵀ, Bᵀ, Dᵀ)` (Eq. 9.28b): its impulse response
    /// sweeps out the observable subspace the way the direct one sweeps out
    /// the controllable subspace.
    #[must_use]
    pub fn adjoint(&self) -> Self {
        Self {
            a: self.a.transpose().to_owned(),
            b: self.c.transpose().to_owned(),
            c: self.b.transpose().to_owned(),
            d: self.d.transpose().to_owned(),
            dt: self.dt,
        }
    }

    /// Controllability Gramian `W_c = Σₖ Aᵏ B Bᵀ (Aᵀ)ᵏ`, from
    /// `A W_c Aᵀ − W_c + BBᵀ = 0`.
    ///
    /// # Errors
    ///
    /// As [`dlyap`]: the model must be stable.
    pub fn gram_ctrb(&self) -> Result<Mat> {
        dlyap(self.a.as_ref(), (&self.b * self.b.transpose()).as_ref())
    }

    /// Observability Gramian `W_o = Σₖ (Aᵀ)ᵏ CᵀC Aᵏ`, from
    /// `Aᵀ W_o A − W_o + CᵀC = 0`.
    ///
    /// # Errors
    ///
    /// As [`dlyap`]: the model must be stable.
    pub fn gram_obsv(&self) -> Result<Mat> {
        dlyap(self.a.transpose(), (self.c.transpose() * &self.c).as_ref())
    }
}

/// Zero-order-hold discretization: `A_d = e^{A dt}`, `B_d = ∫₀^dt e^{Aτ} dτ B`,
/// both read off `exp([A B; 0 0] dt)`.
pub fn c2d(sys: &StateSpace, dt: f64) -> Discrete {
    let (n, q) = (sys.n_states(), sys.n_inputs());
    let m = Mat::from_fn(n + q, n + q, |i, j| match (i < n, j < n) {
        (true, true) => sys.a[(i, j)] * dt,
        (true, false) => sys.b[(i, j - n)] * dt,
        _ => 0.0,
    });
    let e = expm(m.as_ref());
    Discrete {
        a: e.as_ref().submatrix(0, 0, n, n).to_owned(),
        b: e.as_ref().submatrix(0, n, n, q).to_owned(),
        c: sys.c.clone(),
        d: sys.d.clone(),
        dt,
    }
}

/// Output of [`lsim`]: signals stored with **time along columns**.
#[derive(Clone, Debug)]
pub struct LsimResult {
    /// Outputs, `p × N`.
    pub y: Mat,
    /// States, `n × N`.
    pub x: Mat,
}

impl LsimResult {
    /// Output `i` as a time series.
    pub fn output(&self, i: usize) -> Vec<f64> {
        (0..self.y.ncols()).map(|k| self.y[(i, k)]).collect()
    }

    /// State `i` as a time series.
    pub fn state(&self, i: usize) -> Vec<f64> {
        (0..self.x.ncols()).map(|k| self.x[(i, k)]).collect()
    }
}

/// Simulate `sys` driven by sampled inputs `u` (`q × N`, column `k` at time `k·dt`),
/// holding each sample constant over its interval (zero-order hold), from `x0`.
///
/// Like MATLAB's `lsim(sys, u, t, x0)` with uniform `t`; an impulse of area `a`
/// at one sample is `a / dt`.
pub fn lsim(sys: &StateSpace, u: MatRef<'_>, dt: f64, x0: &[f64]) -> Result<LsimResult> {
    c2d(sys, dt).simulate(u, x0)
}

/// Unit-step response to input `input` over `n` samples spaced `dt`, from rest
/// (like MATLAB's `step`).
///
/// # Errors
///
/// [`Error::Dimension`] if `input` is out of range.
pub fn step(sys: &StateSpace, input: usize, dt: f64, n: usize) -> Result<LsimResult> {
    check_input(sys, input)?;
    let u = Mat::from_fn(sys.n_inputs(), n, |i, _| if i == input { 1.0 } else { 0.0 });
    lsim(sys, u.as_ref(), dt, &vec![0.0; sys.n_states()])
}

/// Unit-impulse response to input `input` over `n` samples spaced `dt` (like
/// MATLAB's `impulse`).
///
/// An impulse `δ(t)` moves the state instantly to `x(0⁺) = B e_input`, after
/// which the system evolves freely, so this is exact at the samples; the `D δ(t)`
/// term of a model with feedthrough is not representable and is left out.
///
/// # Errors
///
/// [`Error::Dimension`] if `input` is out of range.
pub fn impulse(sys: &StateSpace, input: usize, dt: f64, n: usize) -> Result<LsimResult> {
    check_input(sys, input)?;
    let x0: Vec<f64> = (0..sys.n_states()).map(|i| sys.b[(i, input)]).collect();
    let free = StateSpace {
        d: Mat::zeros(sys.n_outputs(), sys.n_inputs()),
        ..sys.clone()
    };
    lsim(&free, Mat::zeros(sys.n_inputs(), n).as_ref(), dt, &x0)
}

fn check_input(sys: &StateSpace, input: usize) -> Result<()> {
    if input < sys.n_inputs() {
        Ok(())
    } else {
        Err(Error::Dimension(format!(
            "input {input} out of range for a system with {} inputs",
            sys.n_inputs()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markov_parameters_match_pulse_simulation() {
        let sys = Discrete::new(
            Mat::from_fn(2, 2, |i, j| [[0.5, 0.1], [-0.2, 0.8]][i][j]),
            Mat::from_fn(2, 2, |i, j| [[1.0, 0.0], [0.5, 2.0]][i][j]),
            Mat::from_fn(1, 2, |_, j| [1.0, -1.0][j]),
            Mat::from_fn(1, 2, |_, j| [0.3, 0.0][j]),
            1.0,
        )
        .unwrap();
        let h = sys.markov(6);
        for input in 0..2 {
            let u = Mat::from_fn(2, 6, |i, k| if i == input && k == 0 { 1.0 } else { 0.0 });
            let y = sys.simulate(u.as_ref(), &[0.0, 0.0]).unwrap().y;
            for (k, hk) in h.iter().enumerate() {
                assert!((y[(0, k)] - hk[(0, input)]).abs() < 1e-14);
            }
        }
        // Gramians are the sums of the direct and adjoint impulse responses.
        let wc = sys.gram_ctrb().unwrap();
        let adj = sys.adjoint();
        let mut sum = Mat::zeros(2, 2);
        let mut x = sys.b.clone();
        for _ in 0..500 {
            sum += &x * x.transpose();
            x = &sys.a * &x;
        }
        assert!((&wc - &sum).norm_l2() < 1e-12 * wc.norm_l2());
        assert_eq!(adj.n_inputs(), 1);
    }

    #[test]
    fn impulse_is_derivative_of_step() {
        // G = 1/(s+2): step = (1 − e^{−2t})/2, impulse = e^{−2t}.
        let sys = StateSpace::new(
            Mat::from_fn(1, 1, |_, _| -2.0),
            Mat::from_fn(1, 1, |_, _| 1.0),
            Mat::from_fn(1, 1, |_, _| 1.0),
            Mat::zeros(1, 1),
        )
        .unwrap();
        let (dt, n) = (0.01, 101);
        let s = step(&sys, 0, dt, n).unwrap().output(0);
        let h = impulse(&sys, 0, dt, n).unwrap().output(0);
        let t: f64 = 1.0;
        assert!((s[100] - 0.5 * (1.0 - (-2.0 * t).exp())).abs() < 1e-12);
        assert!((h[100] - (-2.0 * t).exp()).abs() < 1e-12);
        assert!(step(&sys, 1, dt, n).is_err());
    }

    #[test]
    fn first_order_step_response() {
        // ẋ = -x + u, step input: x(t) = 1 - e^{-t}, exact under ZOH.
        let sys =
            StateSpace::full_state(Mat::identity(1, 1) * faer::Scale(-1.0), Mat::identity(1, 1))
                .unwrap();
        let dt = 0.1;
        let u = Mat::from_fn(1, 31, |_, _| 1.0);
        let r = lsim(&sys, u.as_ref(), dt, &[0.0]).unwrap();
        assert!((r.x[(0, 30)] - (1.0 - (-3.0f64).exp())).abs() < 1e-12);
    }
}
