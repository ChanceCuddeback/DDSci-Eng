//! Regularized and robust linear regression (Section 4.4), with scikit-learn's
//! objectives and intercept handling so results can be checked against the notebooks.
//!
//! * [`ridge`]: `‖b − A x − c‖² + α‖x‖²` (scikit-learn's `Ridge`).
//! * [`huber`]: Huber loss with a jointly estimated scale (scikit-learn's
//!   `HuberRegressor`, after Owen 2007), robust to outliers in `b`.
//!
//! The LASSO and the elastic net are in `skeg-lab-sparse`.

use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::optim::{LbfgsOptions, lbfgs};

/// A fitted linear model `b ≈ A x + intercept`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearFit {
    /// Coefficients `x`.
    pub coef: Vec<f64>,
    /// Intercept (0 when not fitted).
    pub intercept: f64,
}

impl LinearFit {
    /// Predictions `A x + intercept`.
    ///
    /// # Panics
    ///
    /// If `A` does not have one column per coefficient.
    pub fn predict(&self, a: MatRef<'_>) -> Vec<f64> {
        assert_eq!(
            a.ncols(),
            self.coef.len(),
            "A has the wrong number of columns"
        );
        (0..a.nrows())
            .map(|i| {
                self.intercept
                    + (0..a.ncols())
                        .map(|j| a[(i, j)] * self.coef[j])
                        .sum::<f64>()
            })
            .collect()
    }
}

fn check_rows(a: MatRef<'_>, b: &[f64]) -> Result<()> {
    if a.nrows() == b.len() {
        Ok(())
    } else {
        Err(Error::Dimension(format!(
            "A has {} rows, b has {}",
            a.nrows(),
            b.len()
        )))
    }
}

/// Column means of `A` and the mean of `b`, or zeros without an intercept.
fn centering(a: MatRef<'_>, b: &[f64], fit_intercept: bool) -> (Vec<f64>, f64) {
    if !fit_intercept {
        return (vec![0.0; a.ncols()], 0.0);
    }
    let m = a.nrows() as f64;
    let a_mean = (0..a.ncols())
        .map(|j| a.col(j).iter().sum::<f64>() / m)
        .collect();
    (a_mean, b.iter().sum::<f64>() / m)
}

/// Ridge regression: minimize `‖b − A x − c‖² + α‖x‖²` with an unpenalized intercept
/// `c` if `fit_intercept` (scikit-learn's `Ridge(alpha)`).
///
/// Solved through the SVD of the centered `A` as `x = V diag(σ/(σ² + α)) Uᵀ b`, which
/// stays accurate when `AᵀA` is too ill-conditioned for the normal equations (the
/// degree-19 polynomial libraries of Section 4.4).
///
/// # Errors
///
/// [`Error::Dimension`] if `b.len()` differs from the rows of `A`;
/// [`Error::InvalidArgument`] if `alpha < 0`; [`Error::Svd`] if the SVD fails.
pub fn ridge(a: MatRef<'_>, b: &[f64], alpha: f64, fit_intercept: bool) -> Result<LinearFit> {
    check_rows(a, b)?;
    if alpha < 0.0 || !alpha.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "alpha must be finite and ≥ 0, got {alpha}"
        )));
    }
    let (a_mean, b_mean) = centering(a, b, fit_intercept);
    let ac = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - a_mean[j]);
    let svd = ac.thin_svd()?;
    let (u, s, v) = (svd.U(), svd.S().column_vector(), svd.V());
    let smax = s.iter().copied().fold(0.0, f64::max);
    let cutoff = a.nrows().max(a.ncols()) as f64 * f64::EPSILON * smax;
    let mut coef = vec![0.0; a.ncols()];
    for (k, &sk) in s.iter().enumerate() {
        if sk <= cutoff && alpha == 0.0 {
            continue;
        }
        let ub: f64 = (0..a.nrows()).map(|i| u[(i, k)] * (b[i] - b_mean)).sum();
        let w = sk / (sk * sk + alpha) * ub;
        coef.iter_mut()
            .enumerate()
            .for_each(|(j, c)| *c += v[(j, k)] * w);
    }
    let intercept = b_mean - a_mean.iter().zip(&coef).map(|(m, c)| m * c).sum::<f64>();
    Ok(LinearFit { coef, intercept })
}

/// Options for [`huber`], with scikit-learn's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HuberOptions {
    /// Residuals beyond `epsilon · scale` count linearly (scikit-learn: 1.35, which
    /// gives 95% efficiency for Gaussian noise).
    pub epsilon: f64,
    /// Ridge penalty `α‖x‖²` on the coefficients (scikit-learn: `1e-4`).
    pub alpha: f64,
    /// Fit an unpenalized intercept.
    pub fit_intercept: bool,
    /// Optimizer settings.
    pub lbfgs: LbfgsOptions,
}

impl Default for HuberOptions {
    fn default() -> Self {
        Self {
            epsilon: 1.35,
            alpha: 1e-4,
            fit_intercept: true,
            lbfgs: LbfgsOptions::default(),
        }
    }
}

/// A fitted Huber regression.
#[derive(Clone, Debug, PartialEq)]
pub struct HuberFit {
    /// Coefficients and intercept.
    pub model: LinearFit,
    /// Estimated residual scale `σ`.
    pub scale: f64,
    /// Indices of samples whose residual exceeds `epsilon · scale`.
    pub outliers: Vec<usize>,
    /// Whether the optimizer met its tolerance.
    pub converged: bool,
}

/// Huber regression (scikit-learn's `HuberRegressor`): minimize over `x`, `c` and the
/// scale `σ > 0`
///
/// `Σ_i [σ + σ H_ε((b_i − a_iᵀx − c)/σ)] + α‖x‖²`,
///
/// where `H_ε(z) = z²` for `|z| ≤ ε` and `2ε|z| − ε²` beyond. Small residuals are
/// treated as in least squares and large ones like absolute deviations, so a few gross
/// outliers barely move the fit; estimating `σ` jointly makes `ε` scale-free. The
/// problem is convex in `(x, c, σ)`; it is solved by L-BFGS with `σ = exp(s)`.
///
/// # Errors
///
/// [`Error::Dimension`] if `b.len()` differs from the rows of `A`;
/// [`Error::InvalidArgument`] if `epsilon < 1` or `alpha < 0`.
pub fn huber(a: MatRef<'_>, b: &[f64], opts: &HuberOptions) -> Result<HuberFit> {
    check_rows(a, b)?;
    if opts.epsilon < 1.0 || opts.alpha < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "need epsilon ≥ 1 and alpha ≥ 0, got {} and {}",
            opts.epsilon, opts.alpha
        )));
    }
    let (m, n) = (a.nrows(), a.ncols());
    let eps = opts.epsilon;
    let p = n + usize::from(opts.fit_intercept);
    // Precondition: optimize over v with x = D v, D = diag(1 / RMS of each column), so
    // that columns of very different size (polynomial libraries) do not stall L-BFGS.
    // The penalty becomes α‖D v‖², so the problem is unchanged.
    let d: Vec<f64> = (0..n)
        .map(|j| {
            let rms = (a.col(j).iter().map(|v| v * v).sum::<f64>() / m as f64).sqrt();
            if rms > 0.0 { 1.0 / rms } else { 1.0 }
        })
        .collect();
    let a_scaled = Mat::from_fn(m, n, |i, j| a[(i, j)] * d[j]);
    let a = a_scaled.as_ref();
    // Parameters: [v (n), c (if fitted), s = ln σ].
    let residuals = |w: &[f64]| -> Vec<f64> {
        let c = if opts.fit_intercept { w[n] } else { 0.0 };
        (0..m)
            .map(|i| b[i] - c - (0..n).map(|j| a[(i, j)] * w[j]).sum::<f64>())
            .collect()
    };
    let objective = |w: &[f64], g: &mut [f64]| -> f64 {
        let sigma = w[p].exp();
        let r = residuals(w);
        g.fill(0.0);
        let mut f = m as f64 * sigma;
        let mut dsigma = m as f64;
        for (i, &ri) in r.iter().enumerate() {
            // dℓ/dr: 2r/σ inside, 2ε sign(r) outside; r = b − a x − c.
            let dr = if ri.abs() <= eps * sigma {
                f += ri * ri / sigma;
                dsigma -= ri * ri / (sigma * sigma);
                2.0 * ri / sigma
            } else {
                f += 2.0 * eps * ri.abs() - sigma * eps * eps;
                dsigma -= eps * eps;
                2.0 * eps * ri.signum()
            };
            for j in 0..n {
                g[j] -= dr * a[(i, j)];
            }
            if opts.fit_intercept {
                g[n] -= dr;
            }
        }
        for j in 0..n {
            let xj = d[j] * w[j];
            f += opts.alpha * xj * xj;
            g[j] += 2.0 * opts.alpha * d[j] * xj;
        }
        g[p] = dsigma * sigma;
        f
    };
    // Start from zero coefficients and the scale of b, like scikit-learn (σ = 1 there).
    let mut w0 = vec![0.0; p + 1];
    if opts.fit_intercept {
        w0[n] = skeg_lab_core::stats::median(b.iter().copied());
    }
    let spread = residuals(&w0).iter().map(|v| v.abs()).sum::<f64>() / m as f64;
    w0[p] = spread.max(f64::MIN_POSITIVE.sqrt()).ln();
    let res = lbfgs(objective, &w0, &opts.lbfgs);

    let scale = res.x[p].exp();
    let outliers = residuals(&res.x)
        .iter()
        .enumerate()
        .filter(|(_, r)| r.abs() > eps * scale)
        .map(|(i, _)| i)
        .collect();
    Ok(HuberFit {
        model: LinearFit {
            coef: res.x[..n].iter().zip(&d).map(|(v, dj)| v * dj).collect(),
            intercept: if opts.fit_intercept { res.x[n] } else { 0.0 },
        },
        scale,
        outliers,
        converged: res.converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    fn data(seed: u64) -> (Mat, Vec<f64>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let nrm = Normal::new(0.0, 1.0).unwrap();
        let a = Mat::from_fn(60, 3, |_, _| nrm.sample(&mut rng));
        let b = (0..60)
            .map(|i| {
                1.5 + 2.0 * a[(i, 0)] - a[(i, 1)] + 0.5 * a[(i, 2)] + 0.1 * nrm.sample(&mut rng)
            })
            .collect();
        (a, b)
    }

    #[test]
    fn ridge_satisfies_normal_equations() {
        let (a, b) = data(1);
        let alpha = 2.5;
        let fit = ridge(a.as_ref(), &b, alpha, true).unwrap();
        // Gradient of the objective vanishes: Aᵀ(A x + c − b) + α x = 0 and Σ residuals = 0.
        let r: Vec<f64> = fit
            .predict(a.as_ref())
            .iter()
            .zip(&b)
            .map(|(p, y)| p - y)
            .collect();
        assert_abs_diff_eq!(r.iter().sum::<f64>(), 0.0, epsilon = 1e-10);
        for j in 0..3 {
            let g: f64 = (0..60).map(|i| a[(i, j)] * r[i]).sum::<f64>() + alpha * fit.coef[j];
            assert_abs_diff_eq!(g, 0.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn ridge_with_zero_alpha_is_least_squares() {
        let (a, b) = data(2);
        let fit = ridge(a.as_ref(), &b, 0.0, false).unwrap();
        let bm = Mat::from_fn(60, 1, |i, _| b[i]);
        let ls = skeg_lab_core::linalg::solve_lstsq(a.as_ref(), bm.as_ref());
        for j in 0..3 {
            assert_abs_diff_eq!(fit.coef[j], ls[(j, 0)], epsilon = 1e-12);
        }
    }

    #[test]
    fn huber_ignores_gross_outliers() {
        let (a, mut b) = data(3);
        for i in [3, 17, 40] {
            b[i] += 50.0;
        }
        let fit = huber(a.as_ref(), &b, &HuberOptions::default()).unwrap();
        assert!(fit.converged);
        assert_abs_diff_eq!(fit.model.intercept, 1.5, epsilon = 0.1);
        for (c, want) in fit.model.coef.iter().zip([2.0, -1.0, 0.5]) {
            assert_abs_diff_eq!(*c, want, epsilon = 0.1);
        }
        for i in [3, 17, 40] {
            assert!(fit.outliers.contains(&i));
        }
        // Least squares is dragged far off by the same outliers.
        let ls = ridge(a.as_ref(), &b, 0.0, true).unwrap();
        assert!((ls.intercept - 1.5).abs() > 1.0);
    }
}
