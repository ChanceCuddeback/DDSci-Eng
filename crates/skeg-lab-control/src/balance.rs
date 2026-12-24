//! Balanced realizations and model reduction (Brunton & Kutz, Sec. 9.2).
//!
//! * [`balancing_transform`]: the first `r` columns of the balancing
//!   transformation `T` (and rows of `T⁻¹`) from a pair of Gramians, and the
//!   Hankel singular values.
//! * [`StateSpace::balred`] / [`Discrete::balred`]: balanced truncation, with
//!   the error bounds of Eq. 9.27, `σ_{r+1} < ‖G − G_r‖∞ ≤ 2 Σ_{j>r} σ_j`.
//! * [`bpod`]: balanced proper orthogonal decomposition (Rowley 2005), the
//!   same reduction computed from direct and adjoint impulse-response snapshots
//!   without forming Gramians.
//!
//! The balancing transformation is computed with the square-root method
//! (Laub et al. 1987) rather than the eigenvectors of `W_c W_o` (Eq. 9.16):
//! factor `W_c = L_c L_cᵀ`, `W_o = L_o L_oᵀ`, take the SVD `L_oᵀ L_c = U Σ Vᵀ`,
//! and set `T = L_c V Σ^{−1/2}`, `T⁻¹ = Σ^{−1/2} Uᵀ L_oᵀ`. Both Gramians become
//! `Σ`, the singular values are the Hankel singular values, and nothing is
//! squared, so tiny values (`10⁻¹⁵` in Fig. 9.3) stay accurate. Like MATLAB's
//! `balreal`, the transformation is unique only up to the sign of each column.

use faer::Side;

use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::{Discrete, StateSpace};

/// Leading part of a balancing transformation. See [`balancing_transform`].
#[derive(Clone, Debug)]
pub struct BalancingTransform {
    /// Hankel singular values `σ₁ ≥ σ₂ ≥ … ≥ σₙ ≥ 0` (all `n` of them).
    pub hsv: Vec<f64>,
    /// First `r` columns of `T` (`n × r`), the balanced modes `Ψ` of Eq. 9.24.
    pub t: Mat,
    /// First `r` rows of `T⁻¹` (`r × n`), `Φᵀ` in Eq. 9.24.
    pub ti: Mat,
}

/// Balancing transformation for Gramians `wc`, `wo`, truncated to order `r`.
///
/// With `x = T z`, the Gramians of the first `r` balanced states are both
/// `diag(σ₁, …, σᵣ)`; `ti * t` is the `r × r` identity.
///
/// # Errors
///
/// [`Error::Dimension`] if the Gramians are not square and the same size or
/// `r` exceeds their size, [`Error::InvalidArgument`] if `σᵣ` is zero (the
/// first `r` states cannot be balanced), and decomposition errors.
pub fn balancing_transform(wc: MatRef<'_>, wo: MatRef<'_>, r: usize) -> Result<BalancingTransform> {
    let n = wc.nrows();
    if wc.ncols() != n || wo.nrows() != n || wo.ncols() != n {
        return Err(Error::Dimension(
            "balancing_transform: Gramians must be square and the same size".into(),
        ));
    }
    if r > n {
        return Err(Error::Dimension(format!(
            "balancing_transform: order {r} exceeds state dimension {n}"
        )));
    }
    let lc = sqrt_factor(wc)?;
    let lo = sqrt_factor(wo)?;
    let svd = (lo.transpose() * &lc).thin_svd()?;
    let hsv: Vec<f64> = svd.S().column_vector().iter().copied().collect();
    if r > 0 && hsv[r - 1] <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "balancing_transform: Hankel singular value {r} is zero"
        )));
    }
    let inv_sqrt: Vec<f64> = hsv[..r].iter().map(|s| 1.0 / s.sqrt()).collect();
    let v = svd.V().subcols(0, r);
    let u = svd.U().subcols(0, r);
    let t = Mat::from_fn(n, r, |i, j| (lc.as_ref().row(i) * v.col(j)) * inv_sqrt[j]);
    let ti = Mat::from_fn(r, n, |i, j| {
        (u.col(i).transpose() * lo.as_ref().row(j).transpose()) * inv_sqrt[i]
    });
    Ok(BalancingTransform { hsv, t, ti })
}

/// Hankel singular values from a pair of Gramians: the square roots of the
/// eigenvalues of `W_c W_o`, computed as the singular values of `L_oᵀ L_c`.
///
/// # Errors
///
/// As [`balancing_transform`].
pub fn hankel_singular_values(wc: MatRef<'_>, wo: MatRef<'_>) -> Result<Vec<f64>> {
    Ok(balancing_transform(wc, wo, 0)?.hsv)
}

/// `L` with `W = L Lᵀ` for a symmetric positive semidefinite `W`, from its
/// eigendecomposition (round-off negative eigenvalues are clipped to zero, so a
/// numerically singular Gramian is fine where a Cholesky factor would fail).
fn sqrt_factor(w: MatRef<'_>) -> Result<Mat> {
    let evd = w.self_adjoint_eigen(Side::Lower)?;
    let s = evd.S().column_vector();
    let u = evd.U();
    Ok(Mat::from_fn(w.nrows(), w.ncols(), |i, j| {
        u[(i, j)] * s[j].max(0.0).sqrt()
    }))
}

/// `(T⁻¹ A T, T⁻¹ B, C T)` for the leading part of a balancing transformation.
fn project(a: &Mat, b: &Mat, c: &Mat, bt: &BalancingTransform) -> (Mat, Mat, Mat) {
    (&bt.ti * a * &bt.t, &bt.ti * b, c * &bt.t)
}

impl StateSpace {
    /// Hankel singular values (like MATLAB's `hsvd`).
    ///
    /// # Errors
    ///
    /// The model must be stable (see [`crate::lyap`]).
    pub fn hsvd(&self) -> Result<Vec<f64>> {
        hankel_singular_values(
            crate::gram_ctrb(self)?.as_ref(),
            crate::gram_obsv(self)?.as_ref(),
        )
    }

    /// Balanced truncation to order `r` (like MATLAB's `balred` with
    /// truncation), returning the reduced model and the transformation. `D` is
    /// kept, so the reduced model matches the full one at infinite frequency.
    ///
    /// # Errors
    ///
    /// The model must be stable, and `σᵣ > 0`.
    pub fn balred(&self, r: usize) -> Result<(Self, BalancingTransform)> {
        let wc = crate::gram_ctrb(self)?;
        let wo = crate::gram_obsv(self)?;
        let bt = balancing_transform(wc.as_ref(), wo.as_ref(), r)?;
        let (a, b, c) = project(&self.a, &self.b, &self.c, &bt);
        Ok((Self::new(a, b, c, self.d.clone())?, bt))
    }
}

impl Discrete {
    /// Hankel singular values (like MATLAB's `hsvd`).
    ///
    /// # Errors
    ///
    /// The model must be stable (see [`crate::dlyap`]).
    pub fn hsvd(&self) -> Result<Vec<f64>> {
        hankel_singular_values(self.gram_ctrb()?.as_ref(), self.gram_obsv()?.as_ref())
    }

    /// Balanced truncation to order `r`; see [`StateSpace::balred`].
    ///
    /// # Errors
    ///
    /// The model must be stable, and `σᵣ > 0`.
    pub fn balred(&self, r: usize) -> Result<(Self, BalancingTransform)> {
        let wc = self.gram_ctrb()?;
        let wo = self.gram_obsv()?;
        let bt = balancing_transform(wc.as_ref(), wo.as_ref(), r)?;
        let (a, b, c) = project(&self.a, &self.b, &self.c, &bt);
        Ok((Self::new(a, b, c, self.d.clone(), self.dt)?, bt))
    }
}

/// A balanced POD model. See [`bpod`].
#[derive(Clone, Debug)]
pub struct Bpod {
    /// Reduced model `(ΦᵀAΨ, ΦᵀB, CΨ, D)`, Eq. 9.35.
    pub model: Discrete,
    /// Direct modes `Ψ = C_d Ṽ Σ̃^{−1/2}` (`n × r`), Eq. 9.34a.
    pub psi: Mat,
    /// Adjoint modes `Φ = O_dᵀ Ũ Σ̃^{−1/2}` (`n × r`), Eq. 9.34b; `ΦᵀΨ = I`.
    pub phi: Mat,
    /// Singular values of the generalized Hankel matrix `H = O_d C_d`, which
    /// approximate the Hankel singular values.
    pub hsv: Vec<f64>,
}

/// Balanced POD (Sec. 9.2, Code 9.2) of a stable discrete model, keeping `r`
/// modes and using `steps` impulse-response snapshots of the direct and the
/// adjoint system (Eq. 9.29: `C_d = [B, AB, …, A^{steps−1}B]`,
/// `O_dᵀ = [Cᵀ, AᵀCᵀ, …]`).
///
/// This approximates balanced truncation from simulation data alone; it is
/// exact when the impulse responses have decayed by `steps`. The book uses
/// `steps = 5r + 1`.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if `r` is zero or exceeds the rank of `H`, and
/// SVD errors.
pub fn bpod(sys: &Discrete, r: usize, steps: usize) -> Result<Bpod> {
    let snapshots = |a: &Mat, b: &Mat| -> Mat {
        let (n, k) = (b.nrows(), b.ncols());
        let mut out = Mat::zeros(n, k * steps);
        let mut x = b.clone();
        for s in 0..steps {
            out.as_mut().subcols_mut(s * k, k).copy_from(&x);
            x = a * &x;
        }
        out
    };
    let direct = snapshots(&sys.a, &sys.b);
    let adjoint = snapshots(&sys.a.transpose().to_owned(), &sys.c.transpose().to_owned());
    let hankel = adjoint.transpose() * &direct;
    let svd = hankel.thin_svd()?;
    let hsv: Vec<f64> = svd.S().column_vector().iter().copied().collect();
    if r == 0 || r > hsv.len() || hsv[r - 1] <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "bpod: order {r} is not supported by the Hankel matrix (rank {})",
            hsv.iter().filter(|&&s| s > 0.0).count()
        )));
    }
    let scale = Mat::from_fn(r, r, |i, j| if i == j { 1.0 / hsv[i].sqrt() } else { 0.0 });
    let psi = &direct * svd.V().subcols(0, r) * &scale;
    let phi = &adjoint * svd.U().subcols(0, r) * &scale;
    let model = Discrete::new(
        phi.transpose() * &sys.a * &psi,
        phi.transpose() * &sys.b,
        &sys.c * &psi,
        sys.d.clone(),
        sys.dt,
    )?;
    Ok(Bpod {
        model,
        psi,
        phi,
        hsv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gram_ctrb, gram_obsv, hinf_norm};
    use approx::assert_relative_eq;

    fn mat(rows: &[&[f64]]) -> Mat {
        Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
    }

    /// Code 9.1: the book's 2-state example.
    fn book_example() -> StateSpace {
        StateSpace::new(
            mat(&[&[-0.75, 1.0], &[-0.3, -0.75]]),
            mat(&[&[2.0], &[1.0]]),
            mat(&[&[1.0, 2.0]]),
            Mat::zeros(1, 1),
        )
        .unwrap()
    }

    #[test]
    fn balanced_gramians_are_equal_and_diagonal() {
        let sys = book_example();
        let (bal, bt) = sys.balred(2).unwrap();
        // Book p. 328: BWc = BWo = diag(1.9439, 0.3207).
        assert_relative_eq!(bt.hsv[0], 1.9439, epsilon = 5e-5);
        assert_relative_eq!(bt.hsv[1], 0.3207, epsilon = 5e-5);
        for w in [gram_ctrb(&bal).unwrap(), gram_obsv(&bal).unwrap()] {
            assert_relative_eq!(w[(0, 0)], bt.hsv[0], epsilon = 1e-12);
            assert_relative_eq!(w[(1, 1)], bt.hsv[1], epsilon = 1e-12);
            assert!(w[(0, 1)].abs() < 1e-12);
        }
        let eye = &bt.ti * &bt.t;
        assert!((&eye - Mat::identity(2, 2)).norm_l2() < 1e-12);
    }

    #[test]
    fn moore_rescaling_example() {
        // Eq. 9.12: x₁ barely controllable, x₂ barely observable; balanced, both
        // states are identical, so σ₁ = σ₂ = 1/(2·10) · 2 = 0.1.
        let sys = StateSpace::new(
            mat(&[&[-10.0, 0.0], &[0.0, -10.0]]),
            mat(&[&[1e-3], &[1e3]]),
            mat(&[&[1e3, 1e-3]]),
            Mat::zeros(1, 1),
        )
        .unwrap();
        let hsv = sys.hsvd().unwrap();
        assert_relative_eq!(hsv[0], 0.1, max_relative = 1e-9);
        assert!(hsv[1] < 1e-6);
    }

    #[test]
    fn truncation_error_bounds_hold() {
        // A 6-state chain with well-separated Hankel singular values.
        let n = 6;
        let a = Mat::from_fn(n, n, |i, j| match (i, j) {
            _ if i == j => -(1.0 + i as f64),
            _ if j == i + 1 => 0.8,
            _ => 0.0,
        });
        let b = Mat::from_fn(n, 1, |i, _| 1.0 / (1.0 + i as f64));
        let c = Mat::from_fn(1, n, |_, j| 1.0 - 0.1 * j as f64);
        let sys = StateSpace::new(a, b, c, Mat::zeros(1, 1)).unwrap();
        let hsv = sys.hsvd().unwrap();
        for r in 1..n {
            let (red, _) = sys.balred(r).unwrap();
            // Error system G − G_r as one state-space model.
            let err = StateSpace::new(
                Mat::from_fn(n + r, n + r, |i, j| match (i < n, j < n) {
                    (true, true) => sys.a[(i, j)],
                    (false, false) => red.a[(i - n, j - n)],
                    _ => 0.0,
                }),
                Mat::from_fn(n + r, 1, |i, _| {
                    if i < n {
                        sys.b[(i, 0)]
                    } else {
                        red.b[(i - n, 0)]
                    }
                }),
                Mat::from_fn(1, n + r, |_, j| {
                    if j < n {
                        sys.c[(0, j)]
                    } else {
                        -red.c[(0, j - n)]
                    }
                }),
                Mat::zeros(1, 1),
            )
            .unwrap();
            let e = hinf_norm(&err).unwrap();
            // Cross-check the norm by dense frequency sampling.
            let sampled = crate::peak_gain(
                &|s: skeg_lab_core::C64| err.eval(s)[(0, 0)],
                &skeg_lab_core::grid::logspace(-4.0, 4.0, 4000),
            );
            assert_relative_eq!(e, sampled.value, max_relative = 1e-6);
            let upper: f64 = 2.0 * hsv[r..].iter().sum::<f64>();
            assert!(
                e > hsv[r] * (1.0 - 1e-6) && e <= upper * (1.0 + 1e-6),
                "r = {r}: {e} vs [{}, {upper}]",
                hsv[r]
            );
        }
    }

    #[test]
    fn bpod_matches_balanced_truncation_when_responses_decay() {
        let sys = crate::c2d(&book_example(), 0.1);
        let (bt, _) = sys.balred(1).unwrap();
        let bp = bpod(&sys, 1, 2000).unwrap();
        assert_relative_eq!(bp.hsv[0], sys.hsvd().unwrap()[0], max_relative = 1e-10);
        for (x, y) in bt.markov(50).iter().zip(bp.model.markov(50)) {
            assert_relative_eq!(x[(0, 0)], y[(0, 0)], epsilon = 1e-10);
        }
        let eye = bp.phi.transpose() * &bp.psi;
        assert!((&eye - Mat::identity(1, 1)).norm_l2() < 1e-12);
    }
}
