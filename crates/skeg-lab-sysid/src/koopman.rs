//! Extended DMD: a finite-dimensional Koopman approximation (Secs 7.4–7.5).
//!
//! The Koopman operator advances *observables* `ψ(x)` along the flow:
//! `ψ(x_{k+1}) = K ψ(x_k)`. Extended DMD (EDMD) evaluates a dictionary of observables
//! on snapshot pairs, `Ψ_X` and `Ψ_Y` (`p × m`, one column per sample), and fits
//! `Ψ_Y ≈ K Ψ_X` by least squares. Left eigenvectors `ξ` of `K`
//! (`ξᵀ K = λ ξᵀ`) give approximate Koopman eigenfunctions `φ(x) = ξᵀ ψ(x)` with
//! `φ(x_{k+1}) = λ φ(x_k)`. When the dictionary spans a Koopman-invariant subspace,
//! as for the slow-manifold example of Sec. 7.4 with `ψ = (x₁, x₂, x₁²)`, the fit is
//! exact.

use skeg_lab_core::linalg::solve_lstsq;
use skeg_lab_core::{C64, Error, Mat, MatRef, Result};

use crate::dmd::CMat;

/// Result of [`edmd`].
#[derive(Clone, Debug)]
pub struct Edmd {
    /// Finite-dimensional Koopman matrix `K` (`p × p`), with `Ψ_Y ≈ K Ψ_X`.
    pub k: Mat,
    /// Eigenvalues of `K`.
    pub eigenvalues: Vec<C64>,
    /// Left eigenvectors of `K`, one column per eigenvalue: the coefficients of the
    /// approximate eigenfunctions in the dictionary.
    pub eigenfunctions: CMat,
}

impl Edmd {
    /// Continuous-time eigenvalues `ln(λ) / Δt`.
    pub fn continuous_eigenvalues(&self, dt: f64) -> Vec<C64> {
        self.eigenvalues
            .iter()
            .map(|l| C64::new(l.norm().ln() / dt, l.arg() / dt))
            .collect()
    }
}

/// EDMD fit `Ψ_Y ≈ K Ψ_X` from dictionary snapshots (`p × m`, one column per sample).
///
/// # Errors
///
/// [`Error::Dimension`] if the two matrices differ in shape or there are fewer
/// samples than observables; propagates eigendecomposition failures.
pub fn edmd(psi_x: MatRef<'_>, psi_y: MatRef<'_>) -> Result<Edmd> {
    let (p, m) = (psi_x.nrows(), psi_x.ncols());
    if psi_y.nrows() != p || psi_y.ncols() != m || m < p {
        return Err(Error::Dimension(format!(
            "edmd: Ψ_X is {p}x{m}, Ψ_Y is {}x{} (need equal shapes and m >= p)",
            psi_y.nrows(),
            psi_y.ncols()
        )));
    }
    // Ψ_Xᵀ Kᵀ = Ψ_Yᵀ.
    let k = solve_lstsq(psi_x.transpose(), psi_y.transpose())
        .transpose()
        .to_owned();
    let eig = k.transpose().eigen()?;
    Ok(Edmd {
        eigenvalues: eig.S().column_vector().iter().copied().collect(),
        eigenfunctions: eig.U().to_owned(),
        k,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The slow-manifold system `ẋ₁ = μ x₁`, `ẋ₂ = λ (x₂ − x₁²)` has the exact
    /// Koopman embedding `y = (x₁, x₂, x₁²)` with eigenvalues `μ, λ, 2μ` (Eq. 7.73).
    #[test]
    fn slow_manifold_embedding_is_exact() {
        let (mu, lam, dt) = (-0.05_f64, -1.0_f64, 0.1_f64);
        // Exact flow map of the system.
        let flow = |x1: f64, x2: f64| {
            let c = lam / (lam - 2.0 * mu);
            let x1n = x1 * (mu * dt).exp();
            let x2n = (x2 - c * x1 * x1) * (lam * dt).exp() + c * x1n * x1n;
            (x1n, x2n)
        };
        let starts = [(1.5, -1.0), (1.0, -1.0), (2.0, -1.0), (-0.5, 3.0)];
        let mut cols_x = Vec::new();
        let mut cols_y = Vec::new();
        for &(mut a, mut b) in &starts {
            for _ in 0..20 {
                let (na, nb) = flow(a, b);
                cols_x.push([a, b, a * a]);
                cols_y.push([na, nb, na * na]);
                (a, b) = (na, nb);
            }
        }
        let psi = |c: &Vec<[f64; 3]>| Mat::from_fn(3, c.len(), |i, j| c[j][i]);
        let fit = edmd(psi(&cols_x).as_ref(), psi(&cols_y).as_ref()).unwrap();
        let mut omega: Vec<f64> = fit
            .continuous_eigenvalues(dt)
            .iter()
            .map(|w| w.re)
            .collect();
        omega.sort_by(f64::total_cmp);
        for (g, w) in omega.iter().zip([lam, 2.0 * mu, mu]) {
            assert!((g - w).abs() < 1e-10, "{omega:?}");
        }
        assert!(edmd(psi(&cols_x).as_ref(), Mat::zeros(3, 2).as_ref()).is_err());
    }
}
