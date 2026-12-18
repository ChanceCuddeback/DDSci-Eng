//! Discretization and simulation of linear systems.

use dds_core::linalg::expm;
use dds_core::{Error, Mat, MatRef, Result};

use crate::StateSpace;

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
    let (n, q, p) = (sys.n_states(), sys.n_inputs(), sys.n_outputs());
    if u.nrows() != q {
        return Err(Error::Dimension(format!(
            "lsim: u has {} rows, system has {q} inputs",
            u.nrows()
        )));
    }
    if x0.len() != n {
        return Err(Error::Dimension(format!(
            "lsim: x0 has length {}, expected {n}",
            x0.len()
        )));
    }
    let d = c2d(sys, dt);
    let steps = u.ncols();
    let mut x = Mat::zeros(n, steps);
    let mut y = Mat::zeros(p, steps);
    let mut xk = Mat::from_fn(n, 1, |i, _| x0[i]);
    for k in 0..steps {
        let uk = u.subcols(k, 1);
        x.as_mut().subcols_mut(k, 1).copy_from(&xk);
        y.as_mut()
            .subcols_mut(k, 1)
            .copy_from(&sys.c * &xk + &sys.d * uk);
        xk = &d.a * &xk + &d.b * uk;
    }
    Ok(LsimResult { y, x })
}

#[cfg(test)]
mod tests {
    use super::*;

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
