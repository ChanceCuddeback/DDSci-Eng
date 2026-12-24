//! Gaussian mixture models fitted by expectation–maximization (Sec. 5.5,
//! Eqs. 5.15–5.21, Code 5.10).
//!
//! The iteration is scikit-learn's `GaussianMixture`: alternate the E-step
//! (posterior membership probabilities, Eq. 5.20) and the M-step (weights, means and
//! covariances, Eqs. 5.21a–c, with `reg_covar` added to each covariance diagonal)
//! until the mean log-likelihood per sample changes by less than `tol`. Started from
//! the same parameters, it reproduces scikit-learn's fit to rounding.
//! [`GaussianMixture::fit`] initializes from a k-means++ clustering, as
//! scikit-learn's default `init_params="kmeans"` does (with a different random
//! stream, so random starts differ).

use std::f64::consts::PI;

use rand::Rng;

use crate::kmeans::{KMeans, KMeansOptions};
use crate::small::{cholesky, forward_sub, half_log_det, logsumexp};
use skeg_lab_core::{Error, Mat, MatRef, Result};

/// Shape of each component's covariance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CovarianceType {
    /// A general symmetric positive definite matrix (`fitgmdist` default).
    #[default]
    Full,
    /// Diagonal (axis-aligned ellipses).
    Diag,
}

/// Fitting options (defaults are scikit-learn's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GmmOptions {
    /// Covariance structure.
    pub covariance_type: CovarianceType,
    /// Stop when the mean log-likelihood changes by less than this (`1e-3`).
    pub tol: f64,
    /// Added to each covariance diagonal for stability (`1e-6`).
    pub reg_covar: f64,
    /// Maximum EM iterations per start (100).
    pub max_iter: usize,
    /// Random starts for [`GaussianMixture::fit`]; the best log-likelihood wins (1).
    pub n_init: usize,
}

impl Default for GmmOptions {
    fn default() -> Self {
        Self {
            covariance_type: CovarianceType::Full,
            tol: 1e-3,
            reg_covar: 1e-6,
            max_iter: 100,
            n_init: 1,
        }
    }
}

/// A fitted Gaussian mixture `f(x) = Σ_p τ_p N(x; μ_p, Σ_p)` (Eq. 5.16).
#[derive(Clone, Debug)]
pub struct GaussianMixture {
    /// Mixing proportions `τ_p`, summing to one.
    pub weights: Vec<f64>,
    /// Component means, `k × d`.
    pub means: Mat,
    /// Component covariances, each `d × d` (diagonal for [`CovarianceType::Diag`]).
    pub covariances: Vec<Mat>,
    /// Covariance structure used.
    pub covariance_type: CovarianceType,
    /// EM iterations of the returned fit.
    pub n_iter: usize,
    /// Whether the last iteration met the tolerance.
    pub converged: bool,
    /// Mean log-likelihood per sample at convergence.
    pub lower_bound: f64,
    /// Lower Cholesky factors of the covariances.
    chol: Vec<Mat>,
}

impl GaussianMixture {
    /// Fit `k` components by EM, starting from a k-means++ clustering (best of
    /// `opts.n_init` starts).
    ///
    /// # Errors
    ///
    /// If `k` is zero or exceeds the number of rows, or a covariance becomes
    /// singular.
    pub fn fit<R: Rng + ?Sized>(
        x: MatRef<'_>,
        k: usize,
        opts: &GmmOptions,
        rng: &mut R,
    ) -> Result<Self> {
        let mut best: Option<Self> = None;
        for _ in 0..opts.n_init.max(1) {
            let km = KMeans::fit(x, k, &KMeansOptions::default(), rng)?;
            let init = Self::from_labels(x, &km.labels, k, opts)?;
            let fit = init.em(x, opts)?;
            if best
                .as_ref()
                .is_none_or(|b| fit.lower_bound > b.lower_bound)
            {
                best = Some(fit);
            }
        }
        best.ok_or_else(|| Error::InvalidArgument("no starts".into()))
    }

    /// Fit by EM from given initial weights, means (`k × d`) and covariances
    /// (scikit-learn's `weights_init`, `means_init` and `precisions_init`, the
    /// latter being the inverses of these covariances).
    ///
    /// # Errors
    ///
    /// On inconsistent shapes or a covariance that is not positive definite.
    pub fn fit_from(
        x: MatRef<'_>,
        weights: &[f64],
        means: MatRef<'_>,
        covariances: &[Mat],
        opts: &GmmOptions,
    ) -> Result<Self> {
        Self::from_parameters(weights, means, covariances, opts.covariance_type)?.em(x, opts)
    }

    /// Fit by EM starting from the parameters of a hard clustering `labels`
    /// (`0..k`), as scikit-learn initializes from its k-means labels.
    ///
    /// # Errors
    ///
    /// On mismatched shapes, an empty cluster, or a singular covariance.
    pub fn fit_from_labels(
        x: MatRef<'_>,
        labels: &[usize],
        k: usize,
        opts: &GmmOptions,
    ) -> Result<Self> {
        crate::check_xy(x, labels)?;
        if labels.iter().any(|&l| l >= k) {
            return Err(Error::InvalidArgument(format!("labels must be below {k}")));
        }
        Self::from_labels(x, labels, k, opts)?.em(x, opts)
    }

    /// Mixture with fixed parameters (no fitting), e.g. to evaluate its density.
    ///
    /// # Errors
    ///
    /// On inconsistent shapes or a covariance that is not positive definite.
    pub fn from_parameters(
        weights: &[f64],
        means: MatRef<'_>,
        covariances: &[Mat],
        covariance_type: CovarianceType,
    ) -> Result<Self> {
        let (k, d) = (means.nrows(), means.ncols());
        if weights.len() != k || covariances.len() != k {
            return Err(Error::Dimension(format!(
                "{} weights and {} covariances for {k} means",
                weights.len(),
                covariances.len()
            )));
        }
        if covariances.iter().any(|c| c.nrows() != d || c.ncols() != d) {
            return Err(Error::Dimension(format!("covariances must be {d} × {d}")));
        }
        let chol = covariances
            .iter()
            .map(|c| cholesky(c.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            weights: weights.to_vec(),
            means: means.to_owned(),
            covariances: covariances.to_vec(),
            covariance_type,
            n_iter: 0,
            converged: false,
            lower_bound: f64::NEG_INFINITY,
            chol,
        })
    }

    /// Parameters estimated from a hard clustering (scikit-learn's initialization
    /// from k-means labels).
    fn from_labels(x: MatRef<'_>, labels: &[usize], k: usize, opts: &GmmOptions) -> Result<Self> {
        let resp = Mat::from_fn(x.nrows(), k, |i, c| f64::from(u8::from(labels[i] == c)));
        let (weights, means, covariances) = m_step(x, resp.as_ref(), opts);
        Self::from_parameters(&weights, means.as_ref(), &covariances, opts.covariance_type)
    }

    /// Run EM from the current parameters.
    fn em(mut self, x: MatRef<'_>, opts: &GmmOptions) -> Result<Self> {
        crate::check_features(x, self.means.ncols())?;
        let mut lower = f64::NEG_INFINITY;
        self.converged = false;
        for it in 1..=opts.max_iter {
            let prev = lower;
            let (mean_log_prob, resp) = self.e_step(x);
            let (w, m, c) = m_step(x, resp.as_ref(), opts);
            self = Self::from_parameters(&w, m.as_ref(), &c, opts.covariance_type)?;
            lower = mean_log_prob;
            self.n_iter = it;
            if (lower - prev).abs() < opts.tol {
                self.converged = true;
                break;
            }
        }
        self.lower_bound = lower;
        Ok(self)
    }

    /// Number of components.
    pub fn n_components(&self) -> usize {
        self.weights.len()
    }

    /// `log τ_p + log N(x_i; μ_p, Σ_p)` for every row and component (`n × k`).
    fn weighted_log_prob(&self, x: MatRef<'_>) -> Mat {
        let (n, d, k) = (x.nrows(), x.ncols(), self.n_components());
        let c0 = d as f64 * (2.0 * PI).ln();
        let mut out = Mat::zeros(n, k);
        for p in 0..k {
            let l = self.chol[p].as_ref();
            let log_det = half_log_det(l);
            let lw = self.weights[p].ln();
            let mut diff = vec![0.0; d];
            for i in 0..n {
                for (j, dj) in diff.iter_mut().enumerate() {
                    *dj = x[(i, j)] - self.means[(p, j)];
                }
                let z = forward_sub(l, &diff);
                let q: f64 = z.iter().map(|v| v * v).sum();
                out[(i, p)] = -0.5 * (c0 + q) - log_det + lw;
            }
        }
        out
    }

    /// E-step: mean log-likelihood and responsibilities (Eq. 5.20).
    fn e_step(&self, x: MatRef<'_>) -> (f64, Mat) {
        let wlp = self.weighted_log_prob(x);
        let (n, k) = (wlp.nrows(), wlp.ncols());
        let mut resp = Mat::zeros(n, k);
        let mut total = 0.0;
        let mut row = vec![0.0; k];
        for i in 0..n {
            for (p, r) in row.iter_mut().enumerate() {
                *r = wlp[(i, p)];
            }
            let norm = logsumexp(&row);
            total += norm;
            for p in 0..k {
                resp[(i, p)] = (row[p] - norm).exp();
            }
        }
        (total / n as f64, resp)
    }

    /// Log of the mixture density at each row (`score_samples`).
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn log_pdf(&self, x: MatRef<'_>) -> Result<Vec<f64>> {
        crate::check_features(x, self.means.ncols())?;
        let wlp = self.weighted_log_prob(x);
        Ok((0..x.nrows())
            .map(|i| {
                let row: Vec<f64> = (0..wlp.ncols()).map(|p| wlp[(i, p)]).collect();
                logsumexp(&row)
            })
            .collect())
    }

    /// Posterior membership probabilities (`n × k`, Eq. 5.19).
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict_proba(&self, x: MatRef<'_>) -> Result<Mat> {
        crate::check_features(x, self.means.ncols())?;
        Ok(self.e_step(x).1)
    }

    /// Most probable component for each row.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict(&self, x: MatRef<'_>) -> Result<Vec<usize>> {
        let p = self.predict_proba(x)?;
        Ok((0..p.nrows())
            .map(|i| crate::argmax((0..p.ncols()).map(|c| p[(i, c)])))
            .collect())
    }

    /// Number of free parameters: weights, means and covariance entries.
    pub fn n_parameters(&self) -> usize {
        let (k, d) = (self.n_components(), self.means.ncols());
        let cov = match self.covariance_type {
            CovarianceType::Full => k * d * (d + 1) / 2,
            CovarianceType::Diag => k * d,
        };
        cov + k * d + k - 1
    }

    /// Total log-likelihood of `x`.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn log_likelihood(&self, x: MatRef<'_>) -> Result<f64> {
        Ok(self.log_pdf(x)?.iter().sum())
    }

    /// Akaike information criterion `−2 log L + 2 p` (`fitgmdist`'s `AIC`).
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn aic(&self, x: MatRef<'_>) -> Result<f64> {
        Ok(-2.0 * self.log_likelihood(x)? + 2.0 * self.n_parameters() as f64)
    }

    /// Bayesian information criterion `−2 log L + p log n`.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn bic(&self, x: MatRef<'_>) -> Result<f64> {
        Ok(-2.0 * self.log_likelihood(x)? + self.n_parameters() as f64 * (x.nrows() as f64).ln())
    }
}

/// M-step (Eqs. 5.21a–c) from responsibilities `resp` (`n × k`), in
/// scikit-learn's arithmetic: `n_k` gets `10 ε` added and `reg_covar` is added to
/// each variance.
fn m_step(x: MatRef<'_>, resp: MatRef<'_>, opts: &GmmOptions) -> (Vec<f64>, Mat, Vec<Mat>) {
    let (n, d, k) = (x.nrows(), x.ncols(), resp.ncols());
    let nk: Vec<f64> = (0..k)
        .map(|p| (0..n).map(|i| resp[(i, p)]).sum::<f64>() + 10.0 * f64::EPSILON)
        .collect();
    let means = Mat::from_fn(k, d, |p, j| {
        (0..n).map(|i| resp[(i, p)] * x[(i, j)]).sum::<f64>() / nk[p]
    });
    let covariances = (0..k)
        .map(|p| match opts.covariance_type {
            CovarianceType::Full => {
                let mut c = Mat::from_fn(d, d, |a, b| {
                    (0..n)
                        .map(|i| {
                            resp[(i, p)] * (x[(i, a)] - means[(p, a)]) * (x[(i, b)] - means[(p, b)])
                        })
                        .sum::<f64>()
                        / nk[p]
                });
                for a in 0..d {
                    c[(a, a)] += opts.reg_covar;
                }
                c
            }
            CovarianceType::Diag => Mat::from_fn(d, d, |a, b| {
                if a == b {
                    let avg_x2 = (0..n)
                        .map(|i| resp[(i, p)] * x[(i, a)] * x[(i, a)])
                        .sum::<f64>()
                        / nk[p];
                    avg_x2 - means[(p, a)] * means[(p, a)] + opts.reg_covar
                } else {
                    0.0
                }
            }),
        })
        .collect();
    let total: f64 = nk.iter().sum();
    let weights = nk.iter().map(|v| v / total).collect();
    (weights, means, covariances)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr_free::normal;

    /// Box–Muller normals without an extra dependency.
    mod rand_distr_free {
        use rand::{Rng, RngExt};
        pub fn normal<R: Rng>(rng: &mut R) -> f64 {
            let u1: f64 = rng.random::<f64>().max(1e-300);
            let u2: f64 = rng.random();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    fn two_blobs(rng: &mut StdRng) -> Mat {
        Mat::from_fn(400, 2, |i, j| {
            let shift = if i < 100 { -3.0 } else { 2.0 };
            let scale = if j == 0 { 1.0 } else { 0.5 };
            shift + scale * normal(rng)
        })
    }

    #[test]
    fn recovers_two_components() {
        let mut rng = StdRng::seed_from_u64(7);
        let x = two_blobs(&mut rng);
        let gmm = GaussianMixture::fit(x.as_ref(), 2, &GmmOptions::default(), &mut rng).unwrap();
        assert!(gmm.converged);
        let small = usize::from(gmm.weights[0] >= gmm.weights[1]);
        assert_relative_eq!(gmm.weights[small], 0.25, epsilon = 0.02);
        assert_relative_eq!(gmm.means[(small, 0)], -3.0, epsilon = 0.2);
        assert_relative_eq!(gmm.covariances[1 - small][(1, 1)], 0.25, epsilon = 0.05);
        // Densities integrate to one on a fine grid (2-D Riemann sum).
        let h = 0.1;
        let grid: Vec<f64> = (0..160_i32).map(|i| -8.0 + h * f64::from(i)).collect();
        let pts = Mat::from_fn(grid.len() * grid.len(), 2, |r, j| {
            if j == 0 {
                grid[r / grid.len()]
            } else {
                grid[r % grid.len()]
            }
        });
        let mass: f64 = gmm
            .log_pdf(pts.as_ref())
            .unwrap()
            .iter()
            .map(|v| v.exp())
            .sum::<f64>()
            * h
            * h;
        assert_relative_eq!(mass, 1.0, epsilon = 1e-3);
        assert_eq!(gmm.n_parameters(), 2 * 3 + 2 * 2 + 1);
        let aic = gmm.aic(x.as_ref()).unwrap();
        assert_relative_eq!(aic, -2.0 * gmm.log_likelihood(x.as_ref()).unwrap() + 22.0);
    }

    #[expect(clippy::float_cmp, reason = "the diagonal model stores exact zeros")]
    #[test]
    fn single_component_is_sample_moments() {
        let mut rng = StdRng::seed_from_u64(3);
        let x = two_blobs(&mut rng);
        let opts = GmmOptions {
            covariance_type: CovarianceType::Diag,
            ..GmmOptions::default()
        };
        let gmm = GaussianMixture::fit(x.as_ref(), 1, &opts, &mut rng).unwrap();
        let n = x.nrows() as f64;
        let m0: f64 = x.col(0).iter().sum::<f64>() / n;
        let v0: f64 = x.col(0).iter().map(|v| (v - m0).powi(2)).sum::<f64>() / n;
        assert_relative_eq!(gmm.means[(0, 0)], m0, epsilon = 1e-12);
        assert_relative_eq!(gmm.covariances[0][(0, 0)], v0 + 1e-6, epsilon = 1e-10);
        assert_eq!(gmm.covariances[0][(0, 1)], 0.0);
        assert_eq!(gmm.n_parameters(), 2 + 2);
    }
}
