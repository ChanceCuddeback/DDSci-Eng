//! Exact dynamic mode decomposition (Sec. 7.2).
//!
//! Given snapshot pairs `X' ≈ A X` (states as columns), DMD finds the leading
//! eigenvalues and eigenvectors of the best-fit linear operator `A = X' X⁺` without
//! forming it:
//!
//! 1. thin SVD `X = U Σ Vᵀ`, truncated to rank `r`;
//! 2. reduced operator `Ã = Uᵣᵀ X' Vᵣ Σᵣ⁻¹` (`r × r`);
//! 3. eigendecomposition `Ã W = W Λ`;
//! 4. exact modes `Φ = X' Vᵣ Σᵣ⁻¹ W`;
//! 5. amplitudes from the first snapshot: `b = (W Λ)⁻¹ Σᵣ Vᵣᵀ[:, 0]`, so that
//!    `Φ Λ b = X' Vᵣ Σᵣ⁻¹ Σᵣ Vᵣᵀ[:, 0] ≈ x₁` (the book's choice, Eq. 7.29 ff.).
//!
//! The predicted state after `k` steps is `x_k ≈ Φ Λᵏ b`.

use skeg_lab_core::faer::linalg::solvers::Solve;
use skeg_lab_core::{C64, Error, Mat, MatRef, Result};
use skeg_lab_decomp::Svd;

/// Complex matrix (`faer::Mat<c64>`).
pub type CMat = skeg_lab_core::faer::Mat<C64>;

/// Result of [`dmd`].
#[derive(Clone, Debug)]
pub struct Dmd {
    /// Exact DMD modes `Φ`, `n × r`, one column per eigenvalue.
    pub modes: CMat,
    /// Discrete-time DMD eigenvalues `λⱼ` (the diagonal of `Λ`), in the order of the
    /// columns of `modes`.
    pub eigenvalues: Vec<C64>,
    /// Mode amplitudes `b` (fitted to the first snapshot).
    pub amplitudes: Vec<C64>,
    /// Reduced operator `Ã = Uᵣᵀ A Uᵣ`, `r × r`.
    pub a_tilde: Mat,
    /// Every singular value of `X` (not only the leading `r`), for choosing the rank.
    pub singular_values: Vec<f64>,
}

impl Dmd {
    /// Rank of the model (number of modes).
    pub fn rank(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Continuous-time eigenvalues `ωⱼ = ln(λⱼ) / Δt`: the real part is a growth rate,
    /// the imaginary part an angular frequency.
    pub fn continuous_eigenvalues(&self, dt: f64) -> Vec<C64> {
        self.eigenvalues
            .iter()
            .map(|&l| {
                let (r, theta) = (l.norm(), l.arg());
                C64::new(r.ln() / dt, theta / dt)
            })
            .collect()
    }

    /// Model prediction `x_k = Re(Φ Λᵏ b)` for `k = 0, …, steps − 1`, as an
    /// `n × steps` matrix. Index `k = 0` is the first snapshot of `X`.
    pub fn predict(&self, steps: usize) -> Mat {
        let (n, r) = (self.modes.nrows(), self.rank());
        let mut out = Mat::zeros(n, steps);
        for k in 0..steps {
            let k = i32::try_from(k).unwrap_or(i32::MAX);
            for j in 0..r {
                let c = self.amplitudes[j] * self.eigenvalues[j].powi(k);
                for i in 0..n {
                    out[(i, k as usize)] += (self.modes[(i, j)] * c).re;
                }
            }
        }
        out
    }
}

/// Exact DMD of the snapshot pairs `X → X'` (states as columns) at rank `r`.
///
/// # Errors
///
/// [`Error::Dimension`] if `X` and `X'` differ in shape or `r` is zero or exceeds the
/// rank available from the SVD; propagates SVD and eigendecomposition failures.
pub fn dmd(x: MatRef<'_>, x_prime: MatRef<'_>, r: usize) -> Result<Dmd> {
    if x.nrows() != x_prime.nrows() || x.ncols() != x_prime.ncols() {
        return Err(Error::Dimension(format!(
            "dmd: X is {}x{} but X' is {}x{}",
            x.nrows(),
            x.ncols(),
            x_prime.nrows(),
            x_prime.ncols()
        )));
    }
    let svd = Svd::new(x)?;
    if r == 0 || r > svd.len() {
        return Err(Error::Dimension(format!(
            "dmd: rank {r} must be in 1..={}",
            svd.len()
        )));
    }
    let t = svd.truncate(r);
    // X' Vᵣ Σᵣ⁻¹ (n × r), shared by Ã and the exact modes.
    let mut xv = x_prime * &t.v;
    for (j, &s) in t.s.iter().enumerate() {
        xv.col_mut(j).iter_mut().for_each(|v| *v /= s);
    }
    let a_tilde = t.u.transpose() * &xv;
    let eig = a_tilde.eigen()?;
    let w = eig.U().to_owned();
    let eigenvalues: Vec<C64> = eig.S().column_vector().iter().copied().collect();

    // b = (W Λ)⁻¹ α₁ with α₁ = Σᵣ Vᵣᵀ[:, 0].
    let modes = to_complex(xv.as_ref()) * &w;
    let mut w_lambda = w;
    for (j, &l) in eigenvalues.iter().enumerate() {
        w_lambda.col_mut(j).iter_mut().for_each(|v| *v *= l);
    }
    let alpha = CMat::from_fn(r, 1, |i, _| C64::new(t.s[i] * t.v[(0, i)], 0.0));
    let b = w_lambda.partial_piv_lu().solve(&alpha);
    let amplitudes = (0..r).map(|i| b[(i, 0)]).collect();

    Ok(Dmd {
        modes,
        eigenvalues,
        amplitudes,
        a_tilde,
        singular_values: svd.s,
    })
}

/// Real matrix as a complex one.
pub fn to_complex(a: MatRef<'_>) -> CMat {
    CMat::from_fn(a.nrows(), a.ncols(), |i, j| C64::new(a[(i, j)], 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Snapshots of a known linear system: DMD at full rank recovers its eigenvalues
    /// and reproduces the trajectory.
    #[test]
    fn recovers_linear_dynamics() {
        // Rotation with decay (eigenvalues 0.9 e^{±0.3i}) and a decaying real mode,
        // lifted into 6 dimensions by a fixed random-ish embedding.
        let (rho, th) = (0.9_f64, 0.3_f64);
        let a = Mat::from_fn(3, 3, |i, j| match (i, j) {
            (0, 0) | (1, 1) => rho * th.cos(),
            (0, 1) => -rho * th.sin(),
            (1, 0) => rho * th.sin(),
            (2, 2) => 0.5,
            _ => 0.0,
        });
        let embed = Mat::from_fn(6, 3, |i, j| ((i + 1) as f64 * (j as f64 + 0.5)).cos());
        let m = 20;
        let mut z = Mat::zeros(3, m);
        z[(0, 0)] = 1.0;
        z[(1, 0)] = 0.2;
        z[(2, 0)] = -0.7;
        for k in 1..m {
            let next = &a * z.col(k - 1);
            z.col_mut(k).copy_from(&next);
        }
        let snaps = &embed * &z;
        let (x, xp) = crate::shift_pair(snaps.as_ref());
        let fit = dmd(x.as_ref(), xp.as_ref(), 3).unwrap();

        let mut got: Vec<C64> = fit.eigenvalues.clone();
        got.sort_by(|p, q| p.im.total_cmp(&q.im));
        let want = [
            C64::new(rho * th.cos(), -rho * th.sin()),
            C64::new(0.5, 0.0),
            C64::new(rho * th.cos(), rho * th.sin()),
        ];
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).norm() < 1e-12, "{g} vs {w}");
        }
        let pred = fit.predict(m - 1);
        let err = (&pred - &x).norm_l2() / x.norm_l2();
        assert!(err < 1e-12, "prediction error {err}");
        // Continuous eigenvalues of the real mode: ln 0.5 / dt.
        let omega = fit.continuous_eigenvalues(0.1);
        assert!(
            omega
                .iter()
                .any(|o| (o.re - 0.5_f64.ln() / 0.1).abs() < 1e-10)
        );
    }

    #[test]
    fn rejects_bad_rank_and_shape() {
        let x = Mat::from_fn(4, 5, |i, j| (i + 2 * j) as f64);
        assert!(dmd(x.as_ref(), x.as_ref(), 0).is_err());
        assert!(dmd(x.as_ref(), x.as_ref(), 6).is_err());
        let y = Mat::zeros(4, 4);
        assert!(dmd(x.as_ref(), y.as_ref(), 2).is_err());
    }
}
