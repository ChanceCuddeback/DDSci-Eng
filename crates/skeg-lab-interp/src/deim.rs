//! The discrete empirical interpolation method (Secs. 12.5–12.6; Chaturantabut &
//! Sorensen 2010) and its QR-pivoted variant Q-DEIM (Drmač & Gugercin 2016).
//!
//! Given a basis `U = [ξ₁ … ξ_p]` (`n × p`) for a nonlinear term, typically the
//! leading left singular vectors of nonlinear snapshots `N`, DEIM picks `p`
//! interpolation rows `ℓ₁ … ℓ_p` and approximates (Eq. 12.17)
//!
//! ```text
//! N ≈ U (PᵀU)⁻¹ Pᵀ N,
//! ```
//!
//! where `P = [e_ℓ₁ … e_ℓ_p]`, so only `p` entries of `N` are ever evaluated. In a
//! Galerkin ROM with modes `Ψ`, the nonlinear term `Ψᴴ N` becomes
//! `Ψᴴ U (PᵀU)⁻¹ · (PᵀN)`; [`DeimInterpolant::project`] builds the `r × p` matrix.
//!
//! Every function is generic over faer's real and complex scalars, because the
//! book's example (the nonlinear Schrödinger equation) is complex.

use skeg_lab_core::faer::Mat;
use skeg_lab_core::faer::MatRef;
use skeg_lab_core::faer::linalg::solvers::{DenseSolveCore, Solve};
use skeg_lab_core::faer::traits::ComplexField;
use skeg_lab_core::faer::traits::math_utils::abs;
use skeg_lab_core::{Error, Result};

use crate::check_indices;

/// `Pᵀ A`: the rows `indices` of `a`, in that order.
///
/// # Panics
///
/// If an index is out of range.
pub fn select_rows<T: ComplexField>(a: MatRef<'_, T>, indices: &[usize]) -> Mat<T> {
    Mat::from_fn(indices.len(), a.ncols(), |i, j| a[(indices[i], j)].clone())
}

/// DEIM interpolation indices for the basis `u` (`n × p`), one per column
/// (Table 12.1, Codes 12.13–12.14):
///
/// 1. `ℓ₁ = argmax |ξ₁|`;
/// 2. for `j = 2 … p`, solve `(PᵀU_{j−1}) c = Pᵀ ξ_j`, form the residual
///    `R = ξ_j − U_{j−1} c`, and take `ℓ_j = argmax |R|`.
///
/// The residual vanishes at the rows already chosen, so the indices are distinct.
/// Ties go to the lowest row index, like MATLAB's `max` and `NumPy`'s `argmax`.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if `u` has no columns or more columns than rows.
pub fn deim<T: ComplexField<Real = f64>>(u: MatRef<'_, T>) -> Result<Vec<usize>> {
    let (n, p) = (u.nrows(), u.ncols());
    if p == 0 || p > n {
        return Err(Error::InvalidArgument(format!(
            "DEIM needs 1 ≤ p ≤ n columns, got p = {p}, n = {n}"
        )));
    }
    let mut idx = vec![argmax_abs(u.col(0).iter())];
    for j in 1..p {
        let uj = u.subcols(0, j);
        let pu = select_rows(uj, &idx);
        let pxi = select_rows(u.subcols(j, 1), &idx);
        let c = pu.partial_piv_lu().solve(pxi);
        let res = u.subcols(j, 1) - uj * &c;
        idx.push(argmax_abs(res.col(0).iter()));
    }
    Ok(idx)
}

/// Q-DEIM interpolation indices: the first `p` column pivots of a column-pivoted QR
/// factorization of `aᵀ` (Code 12.19, `[Q,R,pivot] = qr(NL.')`).
///
/// `a` is `n × m` with candidate rows as rows: either a basis `U` (the usual
/// Q-DEIM, `p ≤` its column count) or, as in the book's Code 12.19, the nonlinear
/// snapshot matrix itself. For a real basis this is the same selection as
/// `skeg_lab_sparse::sensors::qr_sensors` (Sec. 3.8).
///
/// # Errors
///
/// [`Error::InvalidArgument`] if `p` is zero or exceeds `min(n, m)`.
pub fn qdeim<T: ComplexField>(a: MatRef<'_, T>, p: usize) -> Result<Vec<usize>> {
    let (n, m) = (a.nrows(), a.ncols());
    if p == 0 || p > n.min(m) {
        return Err(Error::InvalidArgument(format!(
            "Q-DEIM needs 1 ≤ p ≤ min(n, m) = {}, got {p}",
            n.min(m)
        )));
    }
    let qr = a.transpose().col_piv_qr();
    let (perm, _) = qr.P().arrays();
    Ok(perm[..p].to_vec())
}

fn argmax_abs<'a, T: ComplexField<Real = f64> + 'a>(values: impl Iterator<Item = &'a T>) -> usize {
    let mut best: Option<(usize, f64)> = None;
    for (i, v) in values.enumerate() {
        let a = abs(v);
        if best.is_none_or(|(_, b)| a > b) {
            best = Some((i, a));
        }
    }
    best.map_or(0, |(i, _)| i)
}

/// The DEIM oblique projector for a basis `U` and interpolation rows `P`.
#[derive(Clone, Debug)]
pub struct DeimInterpolant<T: ComplexField> {
    /// Interpolation rows `ℓ₁ … ℓ_p`.
    pub indices: Vec<usize>,
    /// `U (PᵀU)⁻¹` (`n × p`): maps the `p` sampled values to the full field.
    pub operator: Mat<T>,
}

impl<T: ComplexField<Real = f64>> DeimInterpolant<T> {
    /// Interpolant for the basis `u` at the rows `indices` (from [`deim`],
    /// [`qdeim`] or anywhere else).
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] if the number of indices differs from the number of
    /// columns of `u` or an index is out of range; [`Error::InvalidArgument`] if
    /// `PᵀU` is singular (for example, a repeated index).
    pub fn new(u: MatRef<'_, T>, indices: &[usize]) -> Result<Self> {
        if indices.len() != u.ncols() {
            return Err(Error::Dimension(format!(
                "{} indices for a basis of {} columns",
                indices.len(),
                u.ncols()
            )));
        }
        check_indices(indices, u.nrows())?;
        let pu = select_rows(u, indices);
        let inv = pu.partial_piv_lu().inverse();
        if !inv.is_all_finite() {
            return Err(Error::InvalidArgument(
                "PᵀU is singular at these indices".into(),
            ));
        }
        Ok(Self {
            indices: indices.to_vec(),
            operator: u * inv,
        })
    }

    /// Full-field approximation `U (PᵀU)⁻¹ y` from samples `y = PᵀN` (`p × k`, one
    /// column per field). Exact for any field in the span of `U`.
    ///
    /// # Panics
    ///
    /// If `samples` does not have `p` rows.
    pub fn interpolate(&self, samples: MatRef<'_, T>) -> Mat<T> {
        &self.operator * samples
    }

    /// `Ψᴴ U (PᵀU)⁻¹` (`r × p`): the DEIM approximation of the Galerkin projection
    /// `Ψᴴ N` in terms of the samples `PᵀN` (Code 12.16, `P_NL`).
    ///
    /// # Panics
    ///
    /// If `psi` does not have `n` rows.
    pub fn project(&self, psi: MatRef<'_, T>) -> Mat<T> {
        psi.adjoint() * &self.operator
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use skeg_lab_core::C64;

    fn real_basis(n: usize, p: usize) -> Mat<f64> {
        // Orthonormalized smooth bumps of growing frequency.
        let a = Mat::from_fn(n, p, |i, k| {
            let x = i as f64 / (n - 1) as f64;
            ((k + 1) as f64 * std::f64::consts::PI * x).sin() * (1.0 + 0.3 * x)
        });
        a.qr().compute_thin_Q()
    }

    #[test]
    fn deim_indices_are_distinct_and_interpolate_exactly() {
        let u = real_basis(64, 5);
        let idx = deim(u.as_ref()).unwrap();
        assert_eq!(idx.len(), 5);
        let mut s = idx.clone();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), 5);
        // First index is the peak of |ξ₁|.
        let peak = (0..64)
            .max_by(|&a, &b| u[(a, 0)].abs().total_cmp(&u[(b, 0)].abs()))
            .unwrap();
        assert_eq!(idx[0], peak);
        // A field in span(U) is reproduced from its 5 samples.
        let coeffs = Mat::from_fn(5, 1, |i, _| [1.0, -2.0, 0.5, 0.3, 4.0][i]);
        let f = &u * &coeffs;
        let interp = DeimInterpolant::new(u.as_ref(), &idx).unwrap();
        let g = interp.interpolate(select_rows(f.as_ref(), &idx).as_ref());
        for i in 0..64 {
            assert_relative_eq!(g[(i, 0)], f[(i, 0)], epsilon = 1e-10);
        }
        // With Ψ = U the projected operator is (PᵀU)⁻¹, so P_NL · PᵀU = I.
        let pnl = interp.project(u.as_ref());
        let id = &pnl * select_rows(u.as_ref(), &idx);
        for i in 0..5 {
            for j in 0..5 {
                assert_relative_eq!(id[(i, j)], f64::from(u8::from(i == j)), epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn complex_basis_matches_real_for_rotated_modes() {
        // Multiplying each column by a unit phase leaves |ξ| and the residual
        // magnitudes unchanged, so DEIM picks the same rows.
        let u = real_basis(50, 4);
        let uc = Mat::from_fn(50, 4, |i, k| C64::cis(0.7 * k as f64 + 0.2) * u[(i, k)]);
        assert_eq!(deim(uc.as_ref()).unwrap(), deim(u.as_ref()).unwrap());
        assert_eq!(
            qdeim(uc.as_ref(), 4).unwrap(),
            qdeim(u.as_ref(), 4).unwrap()
        );
    }

    #[test]
    fn qdeim_matches_qr_sensors() {
        let u = real_basis(40, 6);
        assert_eq!(
            qdeim(u.as_ref(), 6).unwrap(),
            skeg_lab_sparse::sensors::qr_sensors(u.as_ref(), 6).unwrap()
        );
        assert!(qdeim(u.as_ref(), 7).is_err());
    }

    #[test]
    fn errors() {
        let u = real_basis(10, 3);
        assert!(deim(Mat::<f64>::zeros(3, 0).as_ref()).is_err());
        assert!(DeimInterpolant::new(u.as_ref(), &[0, 1]).is_err());
        assert!(DeimInterpolant::new(u.as_ref(), &[0, 1, 10]).is_err());
        assert!(DeimInterpolant::new(u.as_ref(), &[2, 2, 5]).is_err());
    }
}
