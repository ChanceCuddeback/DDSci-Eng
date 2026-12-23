//! Proximal operators: the building blocks of the L1 and nuclear-norm solvers.

use skeg_lab_core::{Mat, MatRef, Result};
use skeg_lab_decomp::Svd;

/// Soft thresholding `sign(x) · max(|x| − τ, 0)`: the proximal operator of `τ|x|`.
pub fn soft_threshold(x: f64, tau: f64) -> f64 {
    x.signum() * (x.abs() - tau).max(0.0)
}

/// [`soft_threshold`] applied entrywise to a matrix (the book's `shrink`).
pub fn shrink(x: MatRef<'_>, tau: f64) -> Mat {
    Mat::from_fn(x.nrows(), x.ncols(), |i, j| soft_threshold(x[(i, j)], tau))
}

/// Singular value thresholding `U shrink(Σ, τ) Vᵀ`: the proximal operator of the
/// nuclear norm `τ‖X‖_*` (the book's `SVT`).
pub fn svt(x: MatRef<'_>, tau: f64) -> Result<Mat> {
    let svd = Svd::new(x)?;
    // Scale U's columns by the shrunk singular values, then one product with Vᵀ.
    let mut us = svd.u;
    for (k, &s) in svd.s.iter().enumerate() {
        let w = soft_threshold(s, tau);
        us.col_mut(k).iter_mut().for_each(|v| *v *= w);
    }
    Ok(us * svd.v.transpose())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn soft_threshold_cases() {
        assert_relative_eq!(soft_threshold(3.0, 1.0), 2.0);
        assert_relative_eq!(soft_threshold(-3.0, 1.0), -2.0);
        assert_relative_eq!(soft_threshold(0.5, 1.0), 0.0);
    }

    #[test]
    fn svt_drops_small_singular_values() {
        // Rank-1 plus a small rank-1 perturbation: thresholding between them keeps one.
        let u = [1.0, 2.0, -1.0];
        let v = [0.5, -1.0, 2.0, 1.0];
        let w = [0.0, 1.0, 1.0];
        let x = Mat::from_fn(3, 4, |i, j| 3.0 * u[i] * v[j] + 0.01 * w[i] * (j as f64));
        let s = Svd::new(x.as_ref()).unwrap().s;
        let y = svt(x.as_ref(), s[1] * 1.5).unwrap();
        let sy = Svd::new(y.as_ref()).unwrap().s;
        assert_relative_eq!(sy[0], s[0] - 1.5 * s[1], max_relative = 1e-10);
        assert!(sy[1] < 1e-12);
    }
}
