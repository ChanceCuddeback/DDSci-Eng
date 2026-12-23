//! Gappy POD (Secs. 12.1–12.2): reconstruct a field in a known basis from a few
//! point measurements.
//!
//! Given modes `Ψ = [ψ₁ … ψ_r]` (`n × r`) and measurements of `f` at the rows
//! `s = {s₁, …, s_p}`, gappy POD finds coefficients `ã` from the normal equations of
//! a least-squares fit on the measured rows (Eqs. 12.4–12.8),
//!
//! ```text
//! M ã = f̃,   M_jk = Σ_{i∈s} wᵢ ψ_j(xᵢ) ψ_k(xᵢ),   f̃_j = Σ_{i∈s} wᵢ f(xᵢ) ψ_j(xᵢ),
//! ```
//!
//! and reconstructs `f ≈ Ψ ã` (Eq. 12.9). With unit weights this is ordinary least
//! squares on the rows `s`; the book's code uses trapezoidal weights
//! (`trapz(x, P.*(ψ_j.*ψ_k))`), available from
//! [`skeg_lab_core::stats::trapezoid_weights`]. With every row measured and orthonormal
//! modes, `M = I`. The condition number `κ(M)` (Eq. 12.10) measures how well the
//! measurements pin down the coefficients without reference to any particular `f`.

use skeg_lab_core::linalg::{cond, solve};
use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::{check_indices, check_weights};

/// Row indices where `mask` is `true`, in increasing order.
pub fn mask_to_indices(mask: &[bool]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .collect()
}

/// Length-`n` mask that is `true` at each of `indices` (MATLAB's `P = zeros(n,1);
/// P(ns) = 1`). Repeated indices collapse into one measurement.
///
/// # Panics
///
/// If an index is `≥ n`.
pub fn indices_to_mask(n: usize, indices: &[usize]) -> Vec<bool> {
    let mut mask = vec![false; n];
    for &i in indices {
        mask[i] = true;
    }
    mask
}

/// The gappy matrix `M = Ψ_sᵀ W_s Ψ_s` (`r × r`) for measurements at the rows
/// `sensors`, with optional per-row weights `W = diag(w)` (unit weights if `None`).
/// Each listed index contributes once per occurrence, so pass distinct indices
/// (see [`indices_to_mask`] and [`mask_to_indices`]).
///
/// # Errors
///
/// [`Error::Dimension`] for an index out of range or `weights` of the wrong length.
pub fn gappy_matrix(psi: MatRef<'_>, sensors: &[usize], weights: Option<&[f64]>) -> Result<Mat> {
    let n = psi.nrows();
    check_indices(sensors, n)?;
    check_weights(weights, n)?;
    let ws = weighted_rows(psi, sensors, weights);
    let ps = rows(psi, sensors);
    Ok(ws.transpose() * ps)
}

/// Result of a gappy POD fit.
#[derive(Clone, Debug)]
pub struct GappyFit {
    /// Modal coefficients `ã` (length `r`).
    pub coeffs: Vec<f64>,
    /// Reconstruction `Ψ ã` on all `n` rows.
    pub reconstruction: Vec<f64>,
    /// Condition number `κ(M)` of the gappy matrix (Eq. 12.10); `+∞` if `M` is
    /// exactly singular.
    pub condition: f64,
}

/// Gappy POD fit of measurements `y` taken at the rows `sensors` (Eqs. 12.7–12.9):
/// solves `M ã = f̃` by LU with partial pivoting, like the book's `M2\ftild`, and
/// returns the coefficients, the full reconstruction and `κ(M)`.
///
/// With fewer distinct sensors than modes `M` is singular in exact arithmetic; the
/// solve still returns whatever the rounded LU factors give (huge coefficients),
/// which is what the book plots for its first nine sensors in Fig. 12.10. Check
/// [`GappyFit::condition`] before trusting the result.
///
/// # Errors
///
/// [`Error::Dimension`] if `y` and `sensors` differ in length, for an index out of
/// range, or for `weights` of the wrong length; [`Error::Svd`] if the condition
/// number cannot be computed.
pub fn gappy_fit(
    psi: MatRef<'_>,
    sensors: &[usize],
    y: &[f64],
    weights: Option<&[f64]>,
) -> Result<GappyFit> {
    if y.len() != sensors.len() {
        return Err(Error::Dimension(format!(
            "{} sensors but {} measurements",
            sensors.len(),
            y.len()
        )));
    }
    let m = gappy_matrix(psi, sensors, weights)?;
    let ws = weighted_rows(psi, sensors, weights);
    let ym = Mat::from_fn(y.len(), 1, |i, _| y[i]);
    let rhs = ws.transpose() * ym;
    let a = solve(m.as_ref(), rhs.as_ref());
    let coeffs: Vec<f64> = a.col(0).iter().copied().collect();
    let reconstruction = (psi * &a).col(0).iter().copied().collect();
    Ok(GappyFit {
        coeffs,
        reconstruction,
        condition: cond(m.as_ref())?,
    })
}

/// `Ψ_s`: the rows `sensors` of `psi`.
fn rows(psi: MatRef<'_>, sensors: &[usize]) -> Mat {
    Mat::from_fn(sensors.len(), psi.ncols(), |i, j| psi[(sensors[i], j)])
}

/// `W_s Ψ_s`: the rows `sensors` of `psi`, each scaled by its weight.
fn weighted_rows(psi: MatRef<'_>, sensors: &[usize], weights: Option<&[f64]>) -> Mat {
    Mat::from_fn(sensors.len(), psi.ncols(), |i, j| {
        let w = weights.map_or(1.0, |w| w[sensors[i]]);
        w * psi[(sensors[i], j)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use skeg_lab_core::stats::{trapezoid, trapezoid_weights};

    /// Orthonormal cosine basis on `n` points (DCT-II columns).
    fn cosine_basis(n: usize, r: usize) -> Mat {
        Mat::from_fn(n, r, |i, k| {
            let scale = if k == 0 { 1.0 } else { 2f64.sqrt() };
            scale / (n as f64).sqrt()
                * (std::f64::consts::PI * k as f64 * (i as f64 + 0.5) / n as f64).cos()
        })
    }

    #[test]
    fn full_measurements_give_identity_and_projection() {
        let (n, r) = (40, 5);
        let psi = cosine_basis(n, r);
        let all: Vec<usize> = (0..n).collect();
        let m = gappy_matrix(psi.as_ref(), &all, None).unwrap();
        for i in 0..r {
            for j in 0..r {
                assert_relative_eq!(m[(i, j)], f64::from(u8::from(i == j)), epsilon = 1e-12);
            }
        }
        let f: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin()).collect();
        let fit = gappy_fit(psi.as_ref(), &all, &f, None).unwrap();
        // Coefficients are the orthogonal projection Ψᵀ f.
        for k in 0..r {
            let proj: f64 = (0..n).map(|i| psi[(i, k)] * f[i]).sum();
            assert_relative_eq!(fit.coeffs[k], proj, epsilon = 1e-12);
        }
        assert_relative_eq!(fit.condition, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn signal_in_span_is_recovered_from_r_samples() {
        let (n, r) = (60, 4);
        let psi = cosine_basis(n, r);
        let a = [1.0, -0.5, 0.25, 2.0];
        let f: Vec<f64> = (0..n)
            .map(|i| (0..r).map(|k| psi[(i, k)] * a[k]).sum())
            .collect();
        let sensors = [3, 17, 31, 52];
        let y: Vec<f64> = sensors.iter().map(|&i| f[i]).collect();
        let fit = gappy_fit(psi.as_ref(), &sensors, &y, None).unwrap();
        for (g, w) in fit.coeffs.iter().zip(&a) {
            assert_relative_eq!(g, w, epsilon = 1e-10);
        }
        for (g, w) in fit.reconstruction.iter().zip(&f) {
            assert_relative_eq!(g, w, epsilon = 1e-10);
        }
    }

    #[test]
    fn trapezoid_weights_match_book_inner_products() {
        // M_jk = trapz(x, P .* ψ_j .* ψ_k) as in Code 12.3.
        let n = 21;
        let x: Vec<f64> = (0..n).map(|i| -1.0 + 0.1 * i as f64).collect();
        let psi = Mat::from_fn(n, 3, |i, k| x[i].powi(i32::try_from(k).unwrap()));
        let mask: Vec<bool> = (0..n).map(|i| i % 3 == 0 || i == n - 1).collect();
        let sensors = mask_to_indices(&mask);
        let w = trapezoid_weights(&x);
        let m = gappy_matrix(psi.as_ref(), &sensors, Some(&w)).unwrap();
        for j in 0..3 {
            for k in 0..3 {
                let y: Vec<f64> = (0..n)
                    .map(|i| f64::from(u8::from(mask[i])) * psi[(i, j)] * psi[(i, k)])
                    .collect();
                assert_relative_eq!(m[(j, k)], trapezoid(&y, &x), epsilon = 1e-14);
            }
        }
    }

    #[test]
    fn masks_and_errors() {
        let mask = indices_to_mask(5, &[3, 1, 3]);
        assert_eq!(mask, vec![false, true, false, true, false]);
        assert_eq!(mask_to_indices(&mask), vec![1, 3]);
        let psi = cosine_basis(5, 2);
        assert!(gappy_matrix(psi.as_ref(), &[5], None).is_err());
        assert!(gappy_matrix(psi.as_ref(), &[0], Some(&[1.0])).is_err());
        assert!(gappy_fit(psi.as_ref(), &[0, 1], &[1.0], None).is_err());
    }
}
