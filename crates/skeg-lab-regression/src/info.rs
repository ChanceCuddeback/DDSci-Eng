//! Information criteria (Section 4.7): KL divergence between densities, AIC and BIC,
//! and least-squares autoregressive fits to compare by them.

use skeg_lab_core::stats::trapezoid;
use skeg_lab_core::{Error, Mat, Result};

/// Kullback–Leibler divergence `I(f, g) = ∫ f ln(f/g) dx` (Eq. 4.45) of densities
/// sampled at `x`, by the trapezoidal rule (as the book's code does).
///
/// Both densities must be positive wherever they are sampled; the book adds a small
/// constant to its histograms for this reason.
///
/// # Errors
///
/// [`Error::Dimension`] if the lengths differ; [`Error::InvalidArgument`] if `f` or
/// `g` has a non-positive sample.
pub fn kl_divergence(x: &[f64], f: &[f64], g: &[f64]) -> Result<f64> {
    if f.len() != x.len() || g.len() != x.len() {
        return Err(Error::Dimension(format!(
            "x, f, g have lengths {}, {}, {}",
            x.len(),
            f.len(),
            g.len()
        )));
    }
    if f.iter().chain(g).any(|&v| v <= 0.0 || v.is_nan()) {
        return Err(Error::InvalidArgument(
            "densities must be positive at every sample".into(),
        ));
    }
    let integrand: Vec<f64> = f
        .iter()
        .zip(g)
        .map(|(fi, gi)| fi * (fi / gi).ln())
        .collect();
    Ok(trapezoid(&integrand, x))
}

/// Akaike information criterion `AIC = 2K − 2 ln L` (Eq. 4.46) for a model with `k`
/// parameters and maximized log-likelihood `log_l`. Lower is better.
pub fn aic(log_l: f64, k: usize) -> f64 {
    2.0 * k as f64 - 2.0 * log_l
}

/// Bayesian information criterion `BIC = K ln n − 2 ln L` (Eq. 4.47) for `n` samples.
pub fn bic(log_l: f64, k: usize, n: usize) -> f64 {
    k as f64 * (n as f64).ln() - 2.0 * log_l
}

/// An autoregressive model `y_t = c + Σ_{i=1}^p φ_i y_{t−i} + e_t`, `e_t ~ N(0, σ²)`.
#[derive(Clone, Debug, PartialEq)]
pub struct ArFit {
    /// Constant `c`.
    pub constant: f64,
    /// Lag coefficients `φ_1, …, φ_p`.
    pub coef: Vec<f64>,
    /// Maximum-likelihood innovation variance `σ² = RSS / n_obs`.
    pub sigma2: f64,
    /// Conditional Gaussian log-likelihood at the fit.
    pub log_likelihood: f64,
    /// Number of observations used (`len − hold_back`).
    pub n_obs: usize,
}

impl ArFit {
    /// Parameter count `K = p + 2` (lags, constant and variance), as MATLAB's `aicbic`
    /// example in Code 4.20 counts them.
    pub fn n_params(&self) -> usize {
        self.coef.len() + 2
    }

    /// [`aic`] of this fit.
    pub fn aic(&self) -> f64 {
        aic(self.log_likelihood, self.n_params())
    }

    /// [`bic`] of this fit.
    pub fn bic(&self) -> f64 {
        bic(self.log_likelihood, self.n_params(), self.n_obs)
    }
}

/// Fit an AR(`p`) model with a constant by conditional maximum likelihood (ordinary
/// least squares on the lagged values), using `y[hold_back..]` as the targets.
///
/// Comparing models of different orders by AIC/BIC needs the same targets for all of
/// them, so pass the largest order considered as `hold_back` (statsmodels'
/// `AutoReg(y, p, hold_back=…)`). The book's Code 4.20 uses MATLAB's exact
/// likelihood instead, which differs from this conditional one by the contribution of
/// the first `p` samples.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if `hold_back < p` or fewer than `p + 2` targets remain.
pub fn ar_fit(y: &[f64], p: usize, hold_back: usize) -> Result<ArFit> {
    if hold_back < p {
        return Err(Error::InvalidArgument(format!(
            "hold_back ({hold_back}) must be at least the order ({p})"
        )));
    }
    let n_obs = y.len().saturating_sub(hold_back);
    if n_obs < p + 2 {
        return Err(Error::InvalidArgument(format!(
            "{n_obs} targets are too few for an AR({p}) fit"
        )));
    }
    let design = Mat::from_fn(n_obs, p + 1, |i, j| {
        if j == 0 { 1.0 } else { y[hold_back + i - j] }
    });
    let target = Mat::from_fn(n_obs, 1, |i, _| y[hold_back + i]);
    let beta = skeg_lab_core::linalg::solve_lstsq(design.as_ref(), target.as_ref());
    let rss: f64 = (0..n_obs)
        .map(|i| {
            let fit: f64 = (0..=p).map(|j| design[(i, j)] * beta[(j, 0)]).sum();
            (target[(i, 0)] - fit).powi(2)
        })
        .sum();
    let n = n_obs as f64;
    let sigma2 = rss / n;
    let log_likelihood = -0.5 * n * ((2.0 * std::f64::consts::PI).ln() + sigma2.ln() + 1.0);
    Ok(ArFit {
        constant: beta[(0, 0)],
        coef: (1..=p).map(|j| beta[(j, 0)]).collect(),
        sigma2,
        log_likelihood,
        n_obs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    #[test]
    fn kl_of_gaussians_matches_closed_form() {
        // KL(N(0,1) ‖ N(1, 0.8²)) = ln(0.8) + (1 + 1)/(2·0.64) − ½.
        let x = skeg_lab_core::grid::linspace(-12.0, 12.0, 4001);
        let pdf = |m: f64, s: f64| -> Vec<f64> {
            x.iter()
                .map(|v| {
                    (-(v - m).powi(2) / (2.0 * s * s)).exp()
                        / (s * (2.0 * std::f64::consts::PI).sqrt())
                })
                .collect()
        };
        let kl = kl_divergence(&x, &pdf(0.0, 1.0), &pdf(1.0, 0.8)).unwrap();
        assert_abs_diff_eq!(kl, 0.8f64.ln() + 2.0 / 1.28 - 0.5, epsilon = 1e-6);
        assert_abs_diff_eq!(
            kl_divergence(&x, &pdf(0.0, 1.0), &pdf(0.0, 1.0)).unwrap(),
            0.0
        );
    }

    #[test]
    fn criteria_formulas() {
        assert_abs_diff_eq!(aic(-100.0, 3), 206.0);
        assert_abs_diff_eq!(bic(-100.0, 3, 100), 3.0 * 100f64.ln() + 200.0);
    }

    #[test]
    fn ar_fit_recovers_book_process_and_bic_picks_order_two() {
        // Eq. 4.48: x_n = −4 + 0.2 x_{n−1} + 0.5 x_{n−2} + N(0, 2).
        let mut rng = StdRng::seed_from_u64(7);
        let noise = Normal::new(0.0, 2f64.sqrt()).unwrap();
        let mut y = vec![-13.3, -13.3];
        for _ in 0..5000 {
            let n = y.len();
            y.push(-4.0 + 0.2 * y[n - 1] + 0.5 * y[n - 2] + noise.sample(&mut rng));
        }
        let fits: Vec<ArFit> = (1..=3).map(|p| ar_fit(&y, p, 3).unwrap()).collect();
        let f2 = &fits[1];
        assert_abs_diff_eq!(f2.constant, -4.0, epsilon = 0.3);
        assert_abs_diff_eq!(f2.coef[0], 0.2, epsilon = 0.03);
        assert_abs_diff_eq!(f2.coef[1], 0.5, epsilon = 0.03);
        assert_abs_diff_eq!(f2.sigma2, 2.0, epsilon = 0.1);
        let bics: Vec<f64> = fits.iter().map(ArFit::bic).collect();
        assert!(bics[1] < bics[0] && bics[1] < bics[2], "{bics:?}");
    }

    #[test]
    fn ar_fit_rejects_short_hold_back() {
        assert!(ar_fit(&[1.0; 10], 3, 2).is_err());
    }
}
