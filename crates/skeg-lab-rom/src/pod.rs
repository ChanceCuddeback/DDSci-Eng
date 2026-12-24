//! Proper orthogonal decomposition: the SVD of a snapshot matrix (Section 11.2).
//!
//! For snapshots `X = [u₁ … u_m]` (Eq. 11.16), the thin SVD `X = U Σ V*` (Eq. 11.17)
//! gives the POD modes `Ψ = Ũ` (Eq. 11.19), the energy in each mode (`Σ`) and the
//! modes' time histories (`V`). Truncating to `r` modes gives the Galerkin basis of
//! Eq. 11.20, `u(t) ≈ Ψ a(t)`.

use skeg_lab_core::Result;
use skeg_lab_core::faer::traits::ComplexField;
use skeg_lab_core::faer::traits::math_utils::{from_f64, real};
use skeg_lab_core::faer::{Mat, MatRef};

/// POD of a snapshot matrix with real (`f64`) or complex (`C64`) entries.
///
/// Built on faer's thin SVD, like `skeg_lab_decomp::Svd`, but generic over the scalar so
/// complex PDE data (Schrödinger, NLS) work without splitting real and imaginary
/// parts.
#[derive(Clone, Debug)]
pub struct Pod<T> {
    /// POD modes (left singular vectors), `n × k`, orthonormal columns.
    pub modes: Mat<T>,
    /// Singular values, length `k`, descending.
    pub s: Vec<f64>,
    /// Right singular vectors, `m × k`: column `j` is mode `j`'s (normalized) time
    /// history.
    pub v: Mat<T>,
}

impl<T: ComplexField<Real = f64>> Pod<T> {
    /// POD of `snapshots` (`n × m`, states as columns): its thin SVD.
    pub fn new(snapshots: MatRef<'_, T>) -> Result<Self> {
        let svd = snapshots.thin_svd()?;
        Ok(Self {
            modes: svd.U().to_owned(),
            s: svd.S().column_vector().iter().map(real).collect(),
            v: svd.V().to_owned(),
        })
    }

    /// POD with quadrature weights in time (Section 11.4): the SVD of `X W^{1/2}`,
    /// `W = diag(weights)`, so that `X W X*` is the quadrature approximation of the
    /// two-point correlation `R = ∫ u u* dt` (Eq. 11.57) and the modes are its
    /// eigenvectors. Use [`simpson_weights`](crate::simpson_weights) or
    /// [`trapezoid_weights`](crate::trapezoid_weights).
    ///
    /// The book's Eq. 11.70 multiplies the columns by the weights `1 4 2 4 … 4 1`
    /// themselves; that makes `X W² X*`, which is not the quadrature of `R`. Weighting
    /// by `√w` is the consistent choice (Volkwein's lecture notes, the book's
    /// reference \[542\]).
    ///
    /// `v` holds the right singular vectors of the *weighted* matrix; for the time
    /// coefficients of the data use [`Pod::project`], which undoes the weighting.
    pub fn weighted(snapshots: MatRef<'_, T>, weights: &[f64]) -> Result<Self> {
        if weights.len() != snapshots.ncols() {
            return Err(skeg_lab_core::Error::Dimension(format!(
                "{} weights for {} snapshots",
                weights.len(),
                snapshots.ncols()
            )));
        }
        if weights.iter().any(|w| w.is_nan() || *w < 0.0) {
            return Err(skeg_lab_core::Error::InvalidArgument(
                "quadrature weights must be nonnegative".into(),
            ));
        }
        let xw = Mat::from_fn(snapshots.nrows(), snapshots.ncols(), |i, j| {
            snapshots[(i, j)].clone() * from_f64::<T>(weights[j].sqrt())
        });
        Self::new(xw.as_ref())
    }

    /// Number of modes held (`min(n, m)` unless truncated).
    pub fn len(&self) -> usize {
        self.s.len()
    }

    /// Whether no modes are held.
    pub fn is_empty(&self) -> bool {
        self.s.is_empty()
    }

    /// Singular values as percentages of their sum, `100 σ_k / Σσ`: the quantity the
    /// book plots in Figs 11.2, 11.5, 11.7 and 11.10.
    pub fn energy_percent(&self) -> Vec<f64> {
        let total: f64 = self.s.iter().sum::<f64>().max(f64::MIN_POSITIVE);
        self.s.iter().map(|s| 100.0 * s / total).collect()
    }

    /// Cumulative fraction of `Σσ_k` captured by the first `k + 1` modes.
    pub fn cumulative_energy(&self) -> Vec<f64> {
        cumulative_fraction(self.s.iter().copied())
    }

    /// Cumulative fraction of the variance `Σσ_k²` captured by the first `k + 1` modes.
    pub fn cumulative_variance(&self) -> Vec<f64> {
        cumulative_fraction(self.s.iter().map(|s| s * s))
    }

    /// Smallest rank whose cumulative variance `Σσ²` reaches `fraction` (e.g. `0.99`).
    pub fn rank_for_variance(&self, fraction: f64) -> usize {
        first_reaching(&self.cumulative_variance(), fraction, self.len())
    }

    /// Smallest rank whose cumulative energy `Σσ` reaches `fraction`.
    pub fn rank_for_energy(&self, fraction: f64) -> usize {
        first_reaching(&self.cumulative_energy(), fraction, self.len())
    }

    /// Number of singular values above `tol · σ₁`: the numerical rank.
    pub fn numerical_rank(&self, tol: f64) -> usize {
        let cut = tol * self.s.first().copied().unwrap_or(0.0);
        self.s.iter().take_while(|&&s| s > cut).count()
    }

    /// The leading `r` modes `Ψ` (`n × r`), as a view.
    pub fn basis(&self, r: usize) -> MatRef<'_, T> {
        self.modes.as_ref().subcols(0, r.min(self.len()))
    }

    /// Copy of the leading `r` modes, singular values and time histories.
    #[must_use]
    pub fn truncate(&self, r: usize) -> Self {
        let r = r.min(self.len());
        Self {
            modes: self.basis(r).to_owned(),
            s: self.s[..r].to_vec(),
            v: self.v.as_ref().subcols(0, r).to_owned(),
        }
    }

    /// Modal coefficients `a = Ψ* x` of the columns of `x` on the leading `r` modes
    /// (Eqs. 11.28 and 11.38: the projection of a state onto the basis).
    ///
    /// # Panics
    ///
    /// If `x` does not have `n` rows.
    pub fn project(&self, r: usize, x: MatRef<'_, T>) -> Mat<T> {
        self.basis(r).adjoint() * x
    }

    /// States `Ψ a` from modal coefficients (`r × m`), Eq. 11.20.
    ///
    /// # Panics
    ///
    /// If `a` does not have `r` rows.
    pub fn reconstruct(&self, a: MatRef<'_, T>) -> Mat<T> {
        self.basis(a.nrows()) * a
    }

    /// Rank-`r` approximation of `x`: `Ψ Ψ* x`.
    pub fn approximate(&self, r: usize, x: MatRef<'_, T>) -> Mat<T> {
        self.basis(r) * self.project(r, x)
    }
}

fn first_reaching(cum: &[f64], fraction: f64, len: usize) -> usize {
    cum.iter()
        .position(|&c| c >= fraction)
        .map_or(len, |i| i + 1)
}

fn cumulative_fraction(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut acc = 0.0;
    let cum: Vec<f64> = values
        .map(|v| {
            acc += v;
            acc
        })
        .collect();
    let total = acc.max(f64::MIN_POSITIVE);
    cum.into_iter().map(|c| c / total).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use skeg_lab_core::C64;

    fn complex_rank2(n: usize, m: usize) -> Mat<C64> {
        // u(x, t) = f(x) e^{it} + 0.1 g(x) e^{3it}: exactly two POD modes.
        Mat::from_fn(n, m, |i, j| {
            let (x, t) = (i as f64 / n as f64, j as f64 * 0.1);
            C64::new((-(x - 0.5).powi(2) * 20.0).exp(), 0.0) * C64::cis(t)
                + C64::new(0.1 * (6.0 * x).sin(), 0.0) * C64::cis(3.0 * t)
        })
    }

    #[test]
    fn complex_pod_finds_exact_rank_and_reconstructs() {
        let x = complex_rank2(64, 30);
        let pod = Pod::new(x.as_ref()).unwrap();
        assert_eq!(pod.numerical_rank(1e-10), 2);
        let err = (pod.approximate(2, x.as_ref()) - &x).norm_l2() / x.norm_l2();
        assert!(err < 1e-12, "{err}");
        // Modes are orthonormal.
        let g = pod.basis(2).adjoint() * pod.basis(2);
        for i in 0..2 {
            for j in 0..2 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert_relative_eq!(g[(i, j)].re, want, epsilon = 1e-12);
                assert_relative_eq!(g[(i, j)].im, 0.0, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn energy_bookkeeping() {
        let x = Mat::from_fn(10, 6, |i, j| ((i * 3 + j * 5) % 7) as f64 + 0.01 * i as f64);
        let pod = Pod::new(x.as_ref()).unwrap();
        let pct: f64 = pod.energy_percent().iter().sum();
        assert_relative_eq!(pct, 100.0, epsilon = 1e-10);
        assert_relative_eq!(*pod.cumulative_variance().last().unwrap(), 1.0);
        assert_eq!(pod.rank_for_variance(1.0), pod.len());
        assert!(pod.rank_for_energy(0.5) <= pod.rank_for_variance(0.99));
        // Eckart–Young: the rank-r error is the tail of the singular values.
        let r = 2;
        let err = (pod.approximate(r, x.as_ref()) - &x).norm_l2();
        let tail = pod.s[r..].iter().map(|s| s * s).sum::<f64>().sqrt();
        assert_relative_eq!(err, tail, epsilon = 1e-10);
        assert_eq!(pod.truncate(3).len(), 3);
    }

    #[test]
    fn uniform_weights_leave_modes_unchanged() {
        let x = Mat::from_fn(12, 5, |i, j| ((i + 1) as f64).powf((j % 3) as f64) / 10.0);
        let plain = Pod::new(x.as_ref()).unwrap();
        let weighted = Pod::weighted(x.as_ref(), &[4.0; 5]).unwrap();
        for (a, b) in plain.s.iter().zip(&weighted.s) {
            assert_relative_eq!(2.0 * a, *b, epsilon = 1e-12);
        }
        assert!(Pod::weighted(x.as_ref(), &[1.0; 4]).is_err());
    }
}
