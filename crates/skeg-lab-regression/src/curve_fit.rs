//! Classic curve fitting (Section 4.1): polynomial bases and line fits under the
//! `E∞`, `E₁` and `E₂` error norms (Eqs. 4.2–4.4).

use skeg_lab_core::Mat;

use crate::optim::{Minimum, NelderMeadOptions, nelder_mead};

/// Polynomial library `Φ` with columns `x⁰, x¹, …, x^{m−1}` (`m` terms, degree
/// `m − 1`), the matrix the book builds for its regressions in Sections 4.4–4.6.
pub fn vandermonde(x: &[f64], m: usize) -> Mat {
    let mut phi = Mat::zeros(x.len(), m);
    for (i, &xi) in x.iter().enumerate() {
        let mut power = 1.0;
        for j in 0..m {
            phi[(i, j)] = power;
            power *= xi;
        }
    }
    phi
}

/// Evaluate `Σ_j c_j x^j` at each `x` by Horner's rule. Coefficients run from the
/// constant term up, matching [`vandermonde`] (the reverse of `np.polyval`).
pub fn polyval(coef: &[f64], x: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&xi| coef.iter().rev().fold(0.0, |acc, c| acc * xi + c))
        .collect()
}

/// Error norm for a fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitNorm {
    /// Maximum error `E∞ = max_k |f(x_k) − y_k|` (Eq. 4.2).
    LInf,
    /// Mean absolute error `E₁ = (1/n) Σ |f(x_k) − y_k|` (Eq. 4.3).
    L1,
    /// Least-squares error `E₂ = ((1/n) Σ |f(x_k) − y_k|²)^½` (Eq. 4.4).
    L2,
}

impl FitNorm {
    /// The objective the book's code minimizes: `max |r|`, `Σ |r|` or `Σ r²`.
    /// (These share their minimizers with `E∞`, `E₁` and `E₂`.)
    pub fn objective(self, residuals: impl IntoIterator<Item = f64>) -> f64 {
        let r = residuals.into_iter();
        match self {
            Self::LInf => r.fold(0.0, |m, v| m.max(v.abs())),
            Self::L1 => r.map(f64::abs).sum(),
            Self::L2 => r.map(|v| v * v).sum(),
        }
    }
}

/// Fit the line `y ≈ a x + b` by minimizing `norm`'s objective with Nelder–Mead from
/// `start = [a, b]`, like the book's `fminsearch` code (Code 4.1). Returns the
/// optimizer result with `x = [a, b]`.
///
/// The `E∞` and `E₁` objectives are not differentiable, which is why the book uses a
/// derivative-free method; for `E₂` the closed-form least-squares line exists too.
///
/// # Panics
///
/// If `x` and `y` have different lengths.
pub fn line_fit(
    x: &[f64],
    y: &[f64],
    norm: FitNorm,
    start: [f64; 2],
    opts: &NelderMeadOptions,
) -> Minimum {
    assert_eq!(x.len(), y.len(), "x and y lengths differ");
    nelder_mead(
        |p| norm.objective(x.iter().zip(y).map(|(xi, yi)| p[0] * xi + p[1] - yi)),
        &start,
        opts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn vandermonde_and_polyval_agree() {
        let x = [0.0, 0.5, 2.0];
        let c = [1.0, -2.0, 0.5];
        let phi = vandermonde(&x, 3);
        let y = polyval(&c, &x);
        for (i, yi) in y.iter().enumerate() {
            let row: f64 = (0..3).map(|j| phi[(i, j)] * c[j]).sum();
            assert_abs_diff_eq!(row, *yi, epsilon = 1e-15);
        }
        assert_abs_diff_eq!(y[2], 1.0 - 4.0 + 2.0);
    }

    #[test]
    fn line_fit_l2_matches_least_squares() {
        let x: Vec<f64> = (1..=10).map(f64::from).collect();
        let y = [0.2, 0.5, 0.3, 0.7, 1.0, 1.5, 1.8, 2.0, 2.3, 2.2];
        let opts = NelderMeadOptions {
            xatol: 1e-12,
            fatol: 1e-14,
            max_iter: Some(5000),
            max_evaluations: Some(5000),
        };
        let fit = line_fit(&x, &y, FitNorm::L2, [1.0, 1.0], &opts);
        // Normal equations for a line.
        let n = x.len() as f64;
        let (sx, sy) = (x.iter().sum::<f64>(), y.iter().sum::<f64>());
        let sxx: f64 = x.iter().map(|v| v * v).sum();
        let sxy: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        let intercept = (sy - slope * sx) / n;
        assert_abs_diff_eq!(fit.x[0], slope, epsilon = 1e-8);
        assert_abs_diff_eq!(fit.x[1], intercept, epsilon = 1e-8);
    }

    #[test]
    fn linf_fit_equalizes_extreme_residuals() {
        // Chebyshev line through three points: equal-magnitude alternating residuals.
        let x = [0.0, 1.0, 2.0];
        let y = [0.0, 1.0, 0.0];
        let opts = NelderMeadOptions {
            xatol: 1e-12,
            fatol: 1e-14,
            max_iter: Some(5000),
            max_evaluations: Some(5000),
        };
        let fit = line_fit(&x, &y, FitNorm::LInf, [1.0, 1.0], &opts);
        assert_abs_diff_eq!(fit.x[0], 0.0, epsilon = 1e-8);
        assert_abs_diff_eq!(fit.x[1], 0.5, epsilon = 1e-8);
        assert_abs_diff_eq!(fit.f, 0.5, epsilon = 1e-8);
    }
}
