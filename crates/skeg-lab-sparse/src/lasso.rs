//! The LASSO (Section 3.5): sparse regression by L1-penalized least squares, with
//! k-fold cross-validation to pick the penalty and least-squares debiasing; the
//! elastic net (Section 4.4), which adds an L2 penalty; and the square-root LASSO
//! `‖b − A x‖₂ + λ‖x‖₁` of Section 4.3.
//!
//! [`lasso`] and [`elastic_net`] follow scikit-learn's `Lasso` and `ElasticNet`
//! exactly: the objective is `(1/2m)‖b − A x‖² + α ρ ‖x‖₁ + (α (1 − ρ)/2) ‖x‖²` for
//! `m` samples and L1 ratio `ρ` (`ρ = 1` is the LASSO), solved by cyclic coordinate
//! descent with an optional unpenalized intercept, stopping on the duality gap.

use skeg_lab_core::linalg::pinv;
use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::l1::{mul, mul_t};
use crate::prox::soft_threshold;

/// Options for [`lasso`] and [`elastic_net`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LassoOptions {
    /// Fit an unpenalized intercept (scikit-learn's default) by centering `A` and `b`.
    pub fit_intercept: bool,
    /// Stop when the duality gap falls below `tol · ‖b‖²` (scikit-learn's rule; its
    /// default is `1e-4`).
    pub tol: f64,
    /// Maximum passes over the coordinates.
    pub max_iter: usize,
    /// Scale each column of `A` to unit standard deviation before fitting, and return
    /// coefficients in the original units (MATLAB's `lasso` and glmnet do this by
    /// default; scikit-learn does not). The penalty then treats columns of very
    /// different size, such as polynomial terms, alike.
    pub standardize: bool,
}

impl Default for LassoOptions {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            tol: 1e-10,
            max_iter: 100_000,
            standardize: false,
        }
    }
}

/// A fitted LASSO or elastic-net model `b ≈ A x + intercept`.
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
    elastic_net(a, b, alpha, 1.0, opts)
}

/// Fit the elastic net with penalty `alpha` and L1 ratio `l1_ratio` (scikit-learn's
/// `ElasticNet(alpha, l1_ratio).fit(A, b)`): minimize
/// `(1/2m)‖b − A x‖² + α ρ ‖x‖₁ + (α (1 − ρ)/2) ‖x‖²` with `ρ = l1_ratio`.
///
/// The L2 term makes the problem strictly convex, so unlike the LASSO it keeps groups
/// of correlated columns together instead of picking one of them (Section 4.4).
///
/// # Errors
///
/// [`Error::Dimension`] if `b.len()` differs from the rows of `A`;
/// [`Error::InvalidArgument`] if `alpha < 0` or `l1_ratio` is outside `[0, 1]`.
pub fn elastic_net(
    a: MatRef<'_>,
    b: &[f64],
    alpha: f64,
    l1_ratio: f64,
    opts: &LassoOptions,
) -> Result<LassoFit> {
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
    if !(0.0..=1.0).contains(&l1_ratio) {
        return Err(Error::InvalidArgument(format!(
            "l1_ratio must be in [0, 1], got {l1_ratio}"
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
    // Population standard deviation of each (centered) column, or 1 without scaling.
    let x_scale: Vec<f64> = (0..n)
        .map(|j| {
            if !opts.standardize {
                return 1.0;
            }
            let var = a
                .col(j)
                .iter()
                .map(|v| (v - x_mean[j]).powi(2))
                .sum::<f64>()
                / m as f64;
            if var > 0.0 { var.sqrt() } else { 1.0 }
        })
        .collect();
    let x = Mat::from_fn(m, n, |i, j| (a[(i, j)] - x_mean[j]) / x_scale[j]);
    let y: Vec<f64> = b.iter().map(|v| v - y_mean).collect();

    let l1_reg = alpha * l1_ratio * m as f64;
    let l2_reg = alpha * (1.0 - l1_ratio) * m as f64;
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
            if col_norm2[j] == 0.0 && l2_reg == 0.0 {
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
            w[j] = soft_threshold(rho, l1_reg) / (col_norm2[j] + l2_reg);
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
            gap = duality_gap(x.as_ref(), &y, &w, &r, l1_reg, l2_reg);
            if gap < tol {
                converged = true;
                break;
            }
        }
    }
    for (wj, sj) in w.iter_mut().zip(&x_scale) {
        *wj /= sj;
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

/// A square-root LASSO solution (see [`sqrt_lasso`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SqrtLasso {
    /// Coefficients, one column per column of `B`.
    pub x: Mat,
    /// Residual norm `‖B − A X‖_F` at the solution.
    pub residual_norm: f64,
    /// Outer (scale-update) iterations performed.
    pub iterations: usize,
    /// Whether the scale converged and every inner LASSO met its gap tolerance.
    pub converged: bool,
}

/// Square-root LASSO: minimize `‖B − A X‖_F + λ Σ|X_ij|` with no intercept, the
/// objective of the book's overdetermined example in Section 4.3 (Code 4.6), there
/// handed to a generic optimizer. For one right-hand side it is `‖b − A x‖₂ + λ‖x‖₁`.
///
/// Because the residual norm is not squared, the penalty needed to zero a coefficient
/// does not scale with the noise level. It is solved exactly by alternating
/// minimization of the jointly convex `‖R‖²/(2σ) + σ/2 + λ Σ|X_ij|` (the scaled
/// LASSO of Sun & Zhang, 2012): for fixed `σ` each column is a LASSO with penalty
/// `λσ`, and for fixed `X` the best `σ` is `‖R‖_F`. Iteration stops when `σ` changes
/// by less than `tol` relative (`1e-12` is a sensible choice).
///
/// # Errors
///
/// [`Error::Dimension`] if `B` and `A` have different numbers of rows;
/// [`Error::InvalidArgument`] if `lambda < 0`.
pub fn sqrt_lasso(a: MatRef<'_>, b: MatRef<'_>, lambda: f64, tol: f64) -> Result<SqrtLasso> {
    const MAX_OUTER: usize = 500;
    let (m, n) = (a.nrows(), a.ncols());
    if b.nrows() != m {
        return Err(Error::Dimension(format!(
            "A has {m} rows, B has {}",
            b.nrows()
        )));
    }
    if lambda < 0.0 || !lambda.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "lambda must be finite and ≥ 0, got {lambda}"
        )));
    }
    let opts = LassoOptions {
        fit_intercept: false,
        ..LassoOptions::default()
    };
    let residual_norm = |x: &Mat| skeg_lab_core::linalg::frobenius_norm((b - a * x).as_ref());
    if lambda == 0.0 {
        let x = pinv(a)? * b;
        let r = residual_norm(&x);
        return Ok(SqrtLasso {
            x,
            residual_norm: r,
            iterations: 0,
            converged: true,
        });
    }
    let mut x = Mat::zeros(n, b.ncols());
    let mut sigma = residual_norm(&x);
    let mut converged = false;
    let mut iterations = 0;
    while iterations < MAX_OUTER && sigma > 0.0 {
        iterations += 1;
        let mut inner_ok = true;
        for k in 0..b.ncols() {
            let col: Vec<f64> = b.col(k).iter().copied().collect();
            // scikit-learn's (1/2m)-scaled penalty α corresponds to λσ/m.
            let fit = lasso(a, &col, lambda * sigma / m as f64, &opts)?;
            inner_ok &= fit.converged;
            for (j, c) in fit.coef.into_iter().enumerate() {
                x[(j, k)] = c;
            }
        }
        let new_sigma = residual_norm(&x);
        let done = (new_sigma - sigma).abs() <= tol * sigma;
        sigma = new_sigma;
        if done {
            converged = inner_ok;
            break;
        }
    }
    Ok(SqrtLasso {
        x,
        residual_norm: sigma,
        iterations,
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

/// scikit-learn's duality gap for `½‖y − Xw‖² + l1_reg ‖w‖₁ + ½ l2_reg ‖w‖²` (its
/// `cd_fast` formula).
fn duality_gap(x: MatRef<'_>, y: &[f64], w: &[f64], r: &[f64], l1_reg: f64, l2_reg: f64) -> f64 {
    let xta: Vec<f64> = mul_t(x, r)
        .iter()
        .zip(w)
        .map(|(v, wj)| v - l2_reg * wj)
        .collect();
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
    let w_norm2: f64 = w.iter().map(|v| v * v).sum();
    gap += l1_reg * l1 - konst * ry + 0.5 * l2_reg * (1.0 + konst * konst) * w_norm2;
    gap
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn elastic_net_satisfies_kkt_conditions() {
        // Stationarity of (1/2m)‖r‖² + αρ‖w‖₁ + α(1−ρ)/2‖w‖²:
        // Xᵀr/m − α(1−ρ)w = αρ·sign(w) on the support, |·| ≤ αρ off it.
        let m = 30;
        let a = Mat::from_fn(m, 6, |i, j| {
            ((i * 7 + j * 13) % 11) as f64 / 11.0 - 0.4 + 0.05 * j as f64
        });
        let b: Vec<f64> = (0..m)
            .map(|i| (i as f64 * 0.37).sin() + 0.2 * a[(i, 2)])
            .collect();
        let (alpha, rho) = (0.01, 0.3);
        let opts = LassoOptions {
            fit_intercept: false,
            ..LassoOptions::default()
        };
        let fit = elastic_net(a.as_ref(), &b, alpha, rho, &opts).unwrap();
        assert!(fit.converged);
        let r: Vec<f64> = b
            .iter()
            .zip(fit.predict(a.as_ref()))
            .map(|(y, p)| y - p)
            .collect();
        let g = mul_t(a.as_ref(), &r);
        for (j, &w) in fit.coef.iter().enumerate() {
            let s = g[j] / m as f64 - alpha * (1.0 - rho) * w;
            if w == 0.0 {
                assert!(s.abs() <= alpha * rho + 1e-9, "coordinate {j}: {s}");
            } else {
                assert_relative_eq!(s, alpha * rho * w.signum(), epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn standardized_fit_equals_fit_on_scaled_columns() {
        // Standardizing is the same as fitting on columns divided by their std and
        // dividing the coefficients by it afterwards.
        let m = 25;
        let a = Mat::from_fn(m, 3, |i, j| (i as f64 / 5.0).powf(j as f64 + 1.0));
        let b: Vec<f64> = (0..m)
            .map(|i| (i as f64 / 5.0).powi(2) + 0.1 * (i as f64).sin())
            .collect();
        let std: Vec<f64> = (0..3)
            .map(|j| {
                let mean = a.col(j).iter().sum::<f64>() / m as f64;
                (a.col(j).iter().map(|v| (v - mean).powi(2)).sum::<f64>() / m as f64).sqrt()
            })
            .collect();
        let scaled = Mat::from_fn(m, 3, |i, j| a[(i, j)] / std[j]);
        let plain = lasso(scaled.as_ref(), &b, 0.05, &LassoOptions::default()).unwrap();
        let opts = LassoOptions {
            standardize: true,
            ..LassoOptions::default()
        };
        let st = lasso(a.as_ref(), &b, 0.05, &opts).unwrap();
        for ((c, p), sd) in st.coef.iter().zip(&plain.coef).zip(&std) {
            assert_relative_eq!(*c, p / sd, epsilon = 1e-9);
        }
        assert_relative_eq!(st.intercept, plain.intercept, epsilon = 1e-9);
    }

    #[test]
    fn elastic_net_with_unit_ratio_is_lasso() {
        let a = Mat::from_fn(20, 4, |i, j| ((i + 3 * j) % 7) as f64 - 3.0);
        let b: Vec<f64> = (0..20).map(|i| f64::from(i) * 0.1 - 1.0).collect();
        let opts = LassoOptions::default();
        let l = lasso(a.as_ref(), &b, 0.05, &opts).unwrap();
        let e = elastic_net(a.as_ref(), &b, 0.05, 1.0, &opts).unwrap();
        assert_eq!(l, e);
    }

    #[test]
    fn sqrt_lasso_satisfies_optimality_conditions() {
        // Aᵀr/‖r‖ = λ·sign(x) on the support and |Aᵀr/‖r‖| ≤ λ off it.
        let m = 40;
        let a = Mat::from_fn(m, 8, |i, j| {
            ((i * 5 + j * 11) % 13) as f64 / 13.0 + 0.02 * (i * j) as f64 / m as f64
        });
        let b = Mat::from_fn(m, 1, |i, _| (i as f64 * 0.21).cos() + 0.5);
        let lambda = 0.4;
        let sol = sqrt_lasso(a.as_ref(), b.as_ref(), lambda, 1e-13).unwrap();
        assert!(sol.converged);
        let r = &b - &a * &sol.x;
        let g = a.transpose() * &r;
        let rn = sol.residual_norm;
        let mut support = 0;
        for j in 0..8 {
            let (xj, gj) = (sol.x[(j, 0)], g[(j, 0)] / rn);
            if xj == 0.0 {
                assert!(gj.abs() <= lambda + 1e-7, "coordinate {j}: {gj}");
            } else {
                support += 1;
                assert_relative_eq!(gj, lambda * xj.signum(), epsilon = 1e-7);
            }
        }
        assert!(support > 0 && support < 8, "support {support}");
    }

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
