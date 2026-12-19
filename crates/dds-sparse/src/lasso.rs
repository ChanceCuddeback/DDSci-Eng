//! The LASSO (Section 3.5): sparse regression by L1-penalized least squares, with
//! k-fold cross-validation to pick the penalty and least-squares debiasing.
//!
//! Follows scikit-learn's `Lasso` exactly: the objective is
//! `(1/2m)‖b − A x‖² + α‖x‖₁` for `m` samples, solved by cyclic coordinate descent
//! with an optional unpenalized intercept, stopping on the duality gap.

use dds_core::linalg::pinv;
use dds_core::{Error, Mat, MatRef, Result};

use crate::l1::{mul, mul_t};
use crate::prox::soft_threshold;

/// Options for [`lasso`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LassoOptions {
    /// Fit an unpenalized intercept (scikit-learn's default) by centering `A` and `b`.
    pub fit_intercept: bool,
    /// Stop when the duality gap falls below `tol · ‖b‖²` (scikit-learn's rule; its
    /// default is `1e-4`).
    pub tol: f64,
    /// Maximum passes over the coordinates.
    pub max_iter: usize,
}

impl Default for LassoOptions {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            tol: 1e-10,
            max_iter: 100_000,
        }
    }
}

/// A fitted LASSO model `b ≈ A x + intercept`.
#[derive(Clone, Debug, PartialEq)]
pub struct LassoFit {
    /// Coefficients `x`.
    pub coef: Vec<f64>,
    /// Intercept (0 without `fit_intercept`).
    pub intercept: f64,
    /// Coordinate-descent passes performed.
    pub iterations: usize,
    /// Final duality gap (in scikit-learn's unnormalized units).
    pub gap: f64,
    /// Whether the gap tolerance was met.
    pub converged: bool,
}

impl LassoFit {
    /// Predictions `A x + intercept`.
    pub fn predict(&self, a: MatRef<'_>) -> Vec<f64> {
        mul(a, &self.coef)
            .into_iter()
            .map(|v| v + self.intercept)
            .collect()
    }

    /// Coefficient of determination `R² = 1 − SS_res / SS_tot` on `(A, b)`
    /// (scikit-learn's `score`).
    pub fn score(&self, a: MatRef<'_>, b: &[f64]) -> f64 {
        r2(b, &self.predict(a))
    }
}

/// Fit the LASSO with penalty `alpha` (scikit-learn's `Lasso(alpha).fit(A, b)`).
///
/// # Errors
///
/// [`Error::Dimension`] if `b.len()` differs from the rows of `A`;
/// [`Error::InvalidArgument`] if `alpha < 0`.
pub fn lasso(a: MatRef<'_>, b: &[f64], alpha: f64, opts: &LassoOptions) -> Result<LassoFit> {
    let (m, n) = (a.nrows(), a.ncols());
    if b.len() != m {
        return Err(Error::Dimension(format!(
            "A has {m} rows, b has {}",
            b.len()
        )));
    }
    if alpha < 0.0 || !alpha.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "alpha must be finite and ≥ 0, got {alpha}"
        )));
    }
    let (x_mean, y_mean) = if opts.fit_intercept {
        let xm = (0..n)
            .map(|j| a.col(j).iter().sum::<f64>() / m as f64)
            .collect();
        (xm, b.iter().sum::<f64>() / m as f64)
    } else {
        (vec![0.0; n], 0.0)
    };
    let x = Mat::from_fn(m, n, |i, j| a[(i, j)] - x_mean[j]);
    let y: Vec<f64> = b.iter().map(|v| v - y_mean).collect();

    let l1_reg = alpha * m as f64;
    let col_norm2: Vec<f64> = (0..n)
        .map(|j| x.col(j).iter().map(|v| v * v).sum())
        .collect();
    let tol = opts.tol * y.iter().map(|v| v * v).sum::<f64>();
    let mut w = vec![0.0; n];
    let mut r = y.clone();
    let mut gap = f64::INFINITY;
    let mut iterations = 0;
    let mut converged = false;
    for it in 1..=opts.max_iter {
        iterations = it;
        let (mut w_max, mut dw_max) = (0.0f64, 0.0f64);
        for j in 0..n {
            if col_norm2[j] == 0.0 {
                continue;
            }
            let col = x.col(j);
            let old = w[j];
            if old != 0.0 {
                r.iter_mut()
                    .zip(col.iter())
                    .for_each(|(ri, xij)| *ri += old * xij);
            }
            let rho: f64 = col.iter().zip(&r).map(|(xij, ri)| xij * ri).sum();
            w[j] = soft_threshold(rho, l1_reg) / col_norm2[j];
            if w[j] != 0.0 {
                r.iter_mut()
                    .zip(col.iter())
                    .for_each(|(ri, xij)| *ri -= w[j] * xij);
            }
            dw_max = dw_max.max((w[j] - old).abs());
            w_max = w_max.max(w[j].abs());
        }
        // Cheap test first, then the duality gap (scikit-learn's two-stage check).
        if w_max == 0.0 || dw_max / w_max < opts.tol || it == opts.max_iter {
            gap = duality_gap(x.as_ref(), &y, &w, &r, l1_reg);
            if gap < tol {
                converged = true;
                break;
            }
        }
    }
    let intercept = y_mean - x_mean.iter().zip(&w).map(|(xm, wj)| xm * wj).sum::<f64>();
    Ok(LassoFit {
        coef: w,
        intercept,
        iterations,
        gap,
        converged,
    })
}

/// Cross-validation scores over a grid of penalties.
#[derive(Clone, Debug, PartialEq)]
pub struct LassoCv {
    /// The penalties tried.
    pub alphas: Vec<f64>,
    /// Mean held-out `R²` for each penalty.
    pub mean_score: Vec<f64>,
    /// Standard deviation of the held-out `R²` across folds (population, `ddof = 0`).
    pub std_score: Vec<f64>,
    /// The penalty with the highest mean score.
    pub best_alpha: f64,
}

/// k-fold cross-validation of [`lasso`] over `alphas`, scored by `R²`.
///
/// Folds are contiguous and unshuffled, the first `m mod k` one sample larger:
/// scikit-learn's `KFold(k)`, so results match `GridSearchCV(Lasso(), cv=k)`.
///
/// # Errors
///
/// As [`lasso`]; [`Error::InvalidArgument`] if `folds < 2`, `folds > m`, or
/// `alphas` is empty.
pub fn lasso_cv(
    a: MatRef<'_>,
    b: &[f64],
    alphas: &[f64],
    folds: usize,
    opts: &LassoOptions,
) -> Result<LassoCv> {
    let m = a.nrows();
    if folds < 2 || folds > m || alphas.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "need 2 ≤ folds ≤ {m} and at least one alpha (got {folds} folds, {} alphas)",
            alphas.len()
        )));
    }
    let bounds = fold_bounds(m, folds);
    let mut mean_score = Vec::with_capacity(alphas.len());
    let mut std_score = Vec::with_capacity(alphas.len());
    for &alpha in alphas {
        let scores = bounds
            .iter()
            .map(|&(lo, hi)| {
                let train: Vec<usize> = (0..lo).chain(hi..m).collect();
                let at = Mat::from_fn(train.len(), a.ncols(), |i, j| a[(train[i], j)]);
                let bt: Vec<f64> = train.iter().map(|&i| b[i]).collect();
                let fit = lasso(at.as_ref(), &bt, alpha, opts)?;
                let av = a.subrows(lo, hi - lo);
                Ok(fit.score(av, &b[lo..hi]))
            })
            .collect::<Result<Vec<f64>>>()?;
        let mean = scores.iter().sum::<f64>() / folds as f64;
        let var = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / folds as f64;
        mean_score.push(mean);
        std_score.push(var.sqrt());
    }
    let best = (0..alphas.len())
        .max_by(|&i, &j| mean_score[i].total_cmp(&mean_score[j]))
        .unwrap_or(0);
    Ok(LassoCv {
        alphas: alphas.to_vec(),
        mean_score,
        std_score,
        best_alpha: alphas[best],
    })
}

/// Debias a sparse fit: least squares restricted to the nonzero coefficients of `coef`
/// (the book's `pinv(A(:, abs(xL1) > 0)) * b`). Entries off the support stay zero.
pub fn debias(a: MatRef<'_>, b: &[f64], coef: &[f64]) -> Result<Vec<f64>> {
    let support: Vec<usize> = (0..coef.len()).filter(|&j| coef[j] != 0.0).collect();
    let mut out = vec![0.0; coef.len()];
    if support.is_empty() {
        return Ok(out);
    }
    let asub = Mat::from_fn(a.nrows(), support.len(), |i, k| a[(i, support[k])]);
    let vals = mul(pinv(asub.as_ref())?.as_ref(), b);
    for (&j, v) in support.iter().zip(vals) {
        out[j] = v;
    }
    Ok(out)
}

/// `[lo, hi)` ranges of scikit-learn's unshuffled `KFold`.
fn fold_bounds(m: usize, k: usize) -> Vec<(usize, usize)> {
    let mut lo = 0;
    (0..k)
        .map(|f| {
            let size = m / k + usize::from(f < m % k);
            let range = (lo, lo + size);
            lo += size;
            range
        })
        .collect()
}

fn r2(y: &[f64], pred: &[f64]) -> f64 {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let ss_res: f64 = y.iter().zip(pred).map(|(a, b)| (a - b).powi(2)).sum();
    let ss_tot: f64 = y.iter().map(|a| (a - mean).powi(2)).sum();
    1.0 - ss_res / ss_tot
}

/// scikit-learn's duality gap for `½‖y − Xw‖² + l1_reg ‖w‖₁` (its `cd_fast` formula).
fn duality_gap(x: MatRef<'_>, y: &[f64], w: &[f64], r: &[f64], l1_reg: f64) -> f64 {
    let xta = mul_t(x, r);
    let dual_norm = xta.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let r_norm2: f64 = r.iter().map(|v| v * v).sum();
    let (konst, mut gap) = if dual_norm > l1_reg {
        let c = l1_reg / dual_norm;
        (c, 0.5 * (r_norm2 + r_norm2 * c * c))
    } else {
        (1.0, r_norm2)
    };
    let l1: f64 = w.iter().map(|v| v.abs()).sum();
    let ry: f64 = r.iter().zip(y).map(|(a, b)| a * b).sum();
    gap += l1_reg * l1 - konst * ry;
    gap
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn folds_match_kfold() {
        assert_eq!(fold_bounds(10, 3), vec![(0, 4), (4, 7), (7, 10)]);
        assert_eq!(fold_bounds(100, 10)[9], (90, 100));
    }

    #[test]
    fn orthonormal_design_is_soft_thresholding() {
        // With AᵀA = m·I and no intercept, the LASSO solution is soft(Aᵀb/m, α).
        let m = 4;
        // Columns [1, 1, 1, 1] and [1, −1, 1, −1].
        let a = Mat::from_fn(m, 2, |i, j| if j == 1 && i % 2 == 1 { -1.0 } else { 1.0 });
        let b = [3.0, -1.0, 2.0, 0.5];
        let opts = LassoOptions {
            fit_intercept: false,
            ..LassoOptions::default()
        };
        let alpha = 0.3;
        let fit = lasso(a.as_ref(), &b, alpha, &opts).unwrap();
        assert!(fit.converged);
        let atb = mul_t(a.as_ref(), &b);
        for (c, v) in fit.coef.iter().zip(atb) {
            assert_relative_eq!(*c, soft_threshold(v / m as f64, alpha), epsilon = 1e-12);
        }
    }

    #[test]
    fn large_alpha_gives_intercept_only() {
        let a = Mat::from_fn(6, 3, |i, j| (i * 3 + j) as f64 % 4.0);
        let b = [1.0, 2.0, 0.0, 4.0, 3.0, 2.0];
        let fit = lasso(a.as_ref(), &b, 1e3, &LassoOptions::default()).unwrap();
        assert!(fit.coef.iter().all(|&c| c == 0.0));
        assert_relative_eq!(fit.intercept, 2.0, epsilon = 1e-12);
    }
}
