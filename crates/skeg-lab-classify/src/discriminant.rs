//! Linear and quadratic discriminant analysis (Sec. 5.6, Eqs. 5.22–5.25,
//! Codes 5.11–5.13).
//!
//! Both model each class as a Gaussian and pick the class with the largest
//! posterior. [`Lda`] shares one covariance, pooled over the classes with the
//! unbiased `1/(n − K)` normalization of MATLAB's `classify`, which makes the
//! boundaries hyperplanes; [`Qda`] gives each class its own covariance
//! (`1/(n_k − 1)`), which makes them quadrics.
//!
//! scikit-learn (1.10) normalizes by `1/n` and `1/n_k` instead. Its LDA
//! coefficients are therefore `n/(n − K)` times [`Lda::coef`], with the same
//! boundary when the priors are equal. Its QDA decision values differ slightly,
//! and labels flip only for points very close to the boundary.
//! [`fisher_direction`] is the projection of Eq. 5.22 for two classes.

use crate::small::{cholesky, forward_sub, half_log_det, mean_rows};
use skeg_lab_core::{Error, Mat, MatRef, Result};

/// Rows of each class, checking that every class `0..k` occurs at least `min` times.
fn class_rows(labels: &[usize], min: usize) -> Result<Vec<Vec<usize>>> {
    let k = crate::n_classes(labels);
    let mut rows = vec![Vec::new(); k];
    for (i, &l) in labels.iter().enumerate() {
        rows[l].push(i);
    }
    if k < 2 {
        return Err(Error::InvalidArgument("need at least two classes".into()));
    }
    if let Some(c) = rows.iter().position(|r| r.len() < min) {
        return Err(Error::InvalidArgument(format!(
            "class {c} has {} samples, need {min}",
            rows[c].len()
        )));
    }
    Ok(rows)
}

/// Solve `A X = B` for symmetric positive definite `A` given its Cholesky factor.
fn chol_solve(l: MatRef<'_>, b: &[f64]) -> Vec<f64> {
    let d = b.len();
    let z = forward_sub(l, b);
    let mut y = vec![0.0; d];
    for i in (0..d).rev() {
        let s: f64 = (i + 1..d).map(|k| l[(k, i)] * y[k]).sum();
        y[i] = (z[i] - s) / l[(i, i)];
    }
    y
}

/// Linear discriminant analysis.
#[derive(Clone, Debug)]
pub struct Lda {
    /// Class means, `k × d`.
    pub means: Mat,
    /// Class priors (training frequencies).
    pub priors: Vec<f64>,
    /// Pooled within-class covariance, `d × d`.
    pub covariance: Mat,
    /// Discriminant slopes, `k × d`: class `c` scores `coef[c]·x + intercept[c]`
    /// (scikit-learn's multiclass `coef_`, i.e. `Σ⁻¹(μ_c − x̄)`).
    pub coef: Mat,
    /// Discriminant offsets, length `k`.
    pub intercept: Vec<f64>,
}

impl Lda {
    /// Fit to rows `x` with class indices `labels`.
    ///
    /// # Errors
    ///
    /// With fewer than two classes, an empty class, or a singular pooled covariance.
    pub fn fit(x: MatRef<'_>, labels: &[usize]) -> Result<Self> {
        crate::check_xy(x, labels)?;
        let rows = class_rows(labels, 1)?;
        let (n, d, k) = (x.nrows(), x.ncols(), rows.len());
        if n <= k {
            return Err(Error::InvalidArgument(
                "need more samples than classes".into(),
            ));
        }
        let means = Mat::from_fn(k, d, |c, j| mean_rows(x, &rows[c])[j]);
        let priors: Vec<f64> = rows.iter().map(|r| r.len() as f64 / n as f64).collect();
        let mut cov = Mat::zeros(d, d);
        for (i, &l) in labels.iter().enumerate() {
            for a in 0..d {
                for b in 0..d {
                    cov[(a, b)] += (x[(i, a)] - means[(l, a)]) * (x[(i, b)] - means[(l, b)]);
                }
            }
        }
        let fac = 1.0 / (n - k) as f64;
        for a in 0..d {
            for b in 0..d {
                cov[(a, b)] *= fac;
            }
        }
        let l = cholesky(cov.as_ref())?;
        let xbar: Vec<f64> = (0..d)
            .map(|j| (0..k).map(|c| priors[c] * means[(c, j)]).sum())
            .collect();
        let mut coef = Mat::zeros(k, d);
        let mut intercept = vec![0.0; k];
        for c in 0..k {
            let dm: Vec<f64> = (0..d).map(|j| means[(c, j)] - xbar[j]).collect();
            let w = chol_solve(l.as_ref(), &dm);
            let quad: f64 = dm.iter().zip(&w).map(|(a, b)| a * b).sum();
            let shift: f64 = xbar.iter().zip(&w).map(|(a, b)| a * b).sum();
            intercept[c] = -0.5 * quad + priors[c].ln() - shift;
            for j in 0..d {
                coef[(c, j)] = w[j];
            }
        }
        Ok(Self {
            means,
            priors,
            covariance: cov,
            coef,
            intercept,
        })
    }

    /// Discriminant scores, `n × k`.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn scores(&self, x: MatRef<'_>) -> Result<Mat> {
        crate::check_features(x, self.coef.ncols())?;
        let (k, d) = (self.coef.nrows(), self.coef.ncols());
        Ok(Mat::from_fn(x.nrows(), k, |i, c| {
            self.intercept[c] + (0..d).map(|j| self.coef[(c, j)] * x[(i, j)]).sum::<f64>()
        }))
    }

    /// Most likely class for each row.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict(&self, x: MatRef<'_>) -> Result<Vec<usize>> {
        let s = self.scores(x)?;
        Ok((0..s.nrows())
            .map(|i| crate::argmax((0..s.ncols()).map(|c| s[(i, c)])))
            .collect())
    }

    /// Two-class boundary `w·x + b = 0`, positive on the side of class 1
    /// (scikit-learn's binary `coef_` and `intercept_`; MATLAB's
    /// `coeff(1,2).linear` and `.const` are the negatives).
    ///
    /// # Errors
    ///
    /// If the model has more than two classes.
    pub fn boundary(&self) -> Result<(Vec<f64>, f64)> {
        if self.coef.nrows() != 2 {
            return Err(Error::InvalidArgument(
                "boundary is defined for two classes".into(),
            ));
        }
        let w = (0..self.coef.ncols())
            .map(|j| self.coef[(1, j)] - self.coef[(0, j)])
            .collect();
        Ok((w, self.intercept[1] - self.intercept[0]))
    }
}

/// Quadratic discriminant analysis.
#[derive(Clone, Debug)]
pub struct Qda {
    /// Class means, `k × d`.
    pub means: Mat,
    /// Class priors (training frequencies).
    pub priors: Vec<f64>,
    /// Per-class covariances (unbiased), each `d × d`.
    pub covariances: Vec<Mat>,
    chol: Vec<Mat>,
}

impl Qda {
    /// Fit to rows `x` with class indices `labels`.
    ///
    /// # Errors
    ///
    /// With fewer than two classes, a class with fewer than two samples, or a
    /// singular class covariance.
    pub fn fit(x: MatRef<'_>, labels: &[usize]) -> Result<Self> {
        crate::check_xy(x, labels)?;
        let rows = class_rows(labels, 2)?;
        let (n, d, k) = (x.nrows(), x.ncols(), rows.len());
        let means = Mat::from_fn(k, d, |c, j| mean_rows(x, &rows[c])[j]);
        let priors = rows.iter().map(|r| r.len() as f64 / n as f64).collect();
        let covariances: Vec<Mat> = rows
            .iter()
            .enumerate()
            .map(|(c, r)| {
                Mat::from_fn(d, d, |a, b| {
                    r.iter()
                        .map(|&i| (x[(i, a)] - means[(c, a)]) * (x[(i, b)] - means[(c, b)]))
                        .sum::<f64>()
                        / (r.len() - 1) as f64
                })
            })
            .collect();
        let chol = covariances
            .iter()
            .map(|c| cholesky(c.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            means,
            priors,
            covariances,
            chol,
        })
    }

    /// Discriminant scores `−½ (x − μ_c)ᵀ Σ_c⁻¹ (x − μ_c) − ½ log det Σ_c + log π_c`,
    /// `n × k` (scikit-learn's per-class decision values).
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn scores(&self, x: MatRef<'_>) -> Result<Mat> {
        let d = self.means.ncols();
        crate::check_features(x, d)?;
        let k = self.means.nrows();
        let mut out = Mat::zeros(x.nrows(), k);
        let mut diff = vec![0.0; d];
        for c in 0..k {
            let l = self.chol[c].as_ref();
            let hld = half_log_det(l);
            for i in 0..x.nrows() {
                for (j, dj) in diff.iter_mut().enumerate() {
                    *dj = x[(i, j)] - self.means[(c, j)];
                }
                let z = forward_sub(l, &diff);
                let q: f64 = z.iter().map(|v| v * v).sum();
                out[(i, c)] = -0.5 * q - hld + self.priors[c].ln();
            }
        }
        Ok(out)
    }

    /// Most likely class for each row.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict(&self, x: MatRef<'_>) -> Result<Vec<usize>> {
        let s = self.scores(x)?;
        Ok((0..s.nrows())
            .map(|i| crate::argmax((0..s.ncols()).map(|c| s[(i, c)])))
            .collect())
    }
}

/// Fisher's discriminant direction for two classes (Eqs. 5.22–5.25): the unit
/// vector `w ∝ S_W⁻¹ (μ₁ − μ₀)` maximizing `wᵀ S_B w / wᵀ S_W w`, with `S_W` the
/// within-class scatter of Eq. 5.24. Projecting onto `w` separates the class
/// means as far as possible relative to the spread within each class.
///
/// # Errors
///
/// Unless there are exactly two classes, or if `S_W` is singular.
pub fn fisher_direction(x: MatRef<'_>, labels: &[usize]) -> Result<Vec<f64>> {
    crate::check_xy(x, labels)?;
    let rows = class_rows(labels, 1)?;
    if rows.len() != 2 {
        return Err(Error::InvalidArgument(
            "Fisher's direction needs two classes".into(),
        ));
    }
    let d = x.ncols();
    let m0 = mean_rows(x, &rows[0]);
    let m1 = mean_rows(x, &rows[1]);
    let mut sw = Mat::zeros(d, d);
    for (c, m) in [&m0, &m1].into_iter().enumerate() {
        for &i in &rows[c] {
            for a in 0..d {
                for b in 0..d {
                    sw[(a, b)] += (x[(i, a)] - m[a]) * (x[(i, b)] - m[b]);
                }
            }
        }
    }
    let l = cholesky(sw.as_ref())?;
    let dm: Vec<f64> = m1.iter().zip(&m0).map(|(a, b)| a - b).collect();
    let w = chol_solve(l.as_ref(), &dm);
    let norm = w.iter().map(|v| v * v).sum::<f64>().sqrt();
    Ok(w.into_iter().map(|v| v / norm).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Two classes in 2-D with equal spread, shifted along x.
    fn data() -> (Mat, Vec<usize>) {
        let pts = [
            [0.0, 0.0],
            [1.0, 1.0],
            [0.0, 2.0],
            [-1.0, 1.0],
            [4.0, 0.0],
            [5.0, 1.0],
            [4.0, 2.0],
            [3.0, 1.0],
        ];
        let x = Mat::from_fn(8, 2, |i, j| pts[i][j]);
        (x, vec![0, 0, 0, 0, 1, 1, 1, 1])
    }

    #[test]
    fn lda_boundary_is_the_bisector() {
        let (x, y) = data();
        let lda = Lda::fit(x.as_ref(), &y).unwrap();
        // Pooled covariance: each class has variance 2/3 · (4−1)/... — check by hand:
        // deviations (0,-1),(1,0),(0,1),(-1,0) per class; Σ = 2·diag(2,2)/(8−2).
        assert_relative_eq!(lda.covariance[(0, 0)], 4.0 / 6.0, epsilon = 1e-14);
        assert_relative_eq!(lda.covariance[(0, 1)], 0.0, epsilon = 1e-14);
        let (w, b) = lda.boundary().unwrap();
        // Boundary x = 2 (equal priors): w ∝ (1, 0) and −b/w0 = 2.
        assert_relative_eq!(w[1], 0.0, epsilon = 1e-14);
        assert_relative_eq!(-b / w[0], 2.0, epsilon = 1e-14);
        let test = Mat::from_fn(2, 2, |i, j| [[1.9, 7.0], [2.1, -3.0]][i][j]);
        assert_eq!(lda.predict(test.as_ref()).unwrap(), vec![0, 1]);
        let dir = fisher_direction(x.as_ref(), &y).unwrap();
        assert_relative_eq!(dir[0], 1.0, epsilon = 1e-14);
    }

    #[test]
    fn qda_prefers_the_tighter_class_far_out() {
        // Class 0 tight around the origin, class 1 wide around the origin too.
        let pts: Vec<[f64; 2]> = vec![
            [0.1, 0.0],
            [-0.1, 0.0],
            [0.0, 0.1],
            [0.0, -0.1],
            [3.0, 0.0],
            [-3.0, 0.0],
            [0.0, 3.0],
            [0.0, -3.0],
        ];
        let x = Mat::from_fn(8, 2, |i, j| pts[i][j]);
        let y = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let qda = Qda::fit(x.as_ref(), &y).unwrap();
        assert_relative_eq!(qda.covariances[1][(0, 0)], 18.0 / 3.0, epsilon = 1e-14);
        let test = Mat::from_fn(2, 2, |i, _| [0.05, 2.0][i]);
        assert_eq!(qda.predict(test.as_ref()).unwrap(), vec![0, 1]);
        // LDA cannot separate classes with equal means.
        assert!(Lda::fit(x.as_ref(), &[0, 0, 0, 0, 0, 0, 0, 0]).is_err());
    }
}
