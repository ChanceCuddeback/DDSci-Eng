//! Support vector machines (Sec. 5.7, Eqs. 5.26–5.40, Code 5.14).
//!
//! The soft-margin SVM of Eq. 5.31 (hinge loss weighted by `C`) is solved in its
//! dual form
//!
//! ```text
//! min_α ½ Σ_ij α_i α_j y_i y_j K(x_i, x_j) − Σ_i α_i,   0 ≤ α_i ≤ C,   Σ_i y_i α_i = 0,
//! ```
//!
//! by sequential minimal optimization with libsvm's second-order working-set
//! selection (Fan, Chen & Lin 2005), the solver behind scikit-learn's `SVC` and
//! MATLAB's `fitcsvm` default. The classifier is `f(x) = Σ_i α_i y_i K(x_i, x) + b`
//! (Eq. 5.37); only the support vectors (`α_i > 0`) are kept. Labels: class 1 is
//! `y = +1` (positive `f`), class 0 is `y = −1`.
//!
//! The kernel matrix is formed in full, so memory grows as `n²`: fine for the
//! book's few hundred samples.

use crate::small::sq_dist;
use skeg_lab_core::{Error, Mat, MatRef, Result};

/// Kernel function `K(x_j, x)` (Eq. 5.38).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    /// `x_j · x`: the linear SVM of Eq. 5.31.
    Linear,
    /// `exp(−γ ‖x_j − x‖²)` (Eq. 5.40a with `γ = 1/σ²`).
    Rbf {
        /// Inverse squared width. scikit-learn's `gamma='auto'` is `1/d`;
        /// MATLAB's `fitcsvm(..., 'KernelFunction', 'RBF')` default is `γ = 1`.
        gamma: f64,
    },
    /// `(γ x_j · x + c₀)^N` (Eq. 5.40b is `γ = 1`, `c₀ = 1`).
    Poly {
        /// Degree `N`.
        degree: i32,
        /// Scale of the inner product.
        gamma: f64,
        /// Constant term.
        coef0: f64,
    },
}

impl Kernel {
    /// `K(a_i, b_j)` for rows `i` of `a` and `j` of `b`.
    pub fn eval(&self, a: MatRef<'_>, i: usize, b: MatRef<'_>, j: usize) -> f64 {
        let dot = || (0..a.ncols()).map(|k| a[(i, k)] * b[(j, k)]).sum::<f64>();
        match *self {
            Self::Linear => dot(),
            Self::Rbf { gamma } => (-gamma * sq_dist(a, i, b, j)).exp(),
            Self::Poly {
                degree,
                gamma,
                coef0,
            } => (gamma * dot() + coef0).powi(degree),
        }
    }
}

/// Solver options (defaults are scikit-learn's `SVC`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvmOptions {
    /// Weight `C` of the hinge loss (the box constraint), `1.0`.
    pub c: f64,
    /// Stop when the maximal KKT violation `m(α) − M(α)` falls below this (`1e-3`).
    pub tol: f64,
    /// Iteration cap (10⁷).
    pub max_iter: usize,
}

impl Default for SvmOptions {
    fn default() -> Self {
        Self {
            c: 1.0,
            tol: 1e-3,
            max_iter: 10_000_000,
        }
    }
}

/// A trained two-class SVM.
#[derive(Clone, Debug)]
pub struct Svm {
    /// Kernel used.
    pub kernel: Kernel,
    /// Training-row indices of the support vectors.
    pub support: Vec<usize>,
    /// Support vectors, one per row.
    pub support_vectors: Mat,
    /// `α_i y_i` for each support vector (scikit-learn's `dual_coef_`).
    pub dual_coef: Vec<f64>,
    /// Offset `b` (`−ρ` in libsvm).
    pub intercept: f64,
    /// SMO iterations performed.
    pub n_iter: usize,
}

impl Svm {
    /// Train on rows `x` with labels `labels ∈ {0, 1}`.
    ///
    /// # Errors
    ///
    /// If the labels are not two classes `0` and `1`, both present, or `C ≤ 0`.
    pub fn fit(x: MatRef<'_>, labels: &[usize], kernel: Kernel, opts: &SvmOptions) -> Result<Self> {
        // libsvm's floor for a non-positive second-order curvature.
        const TAU: f64 = 1e-12;
        crate::check_xy(x, labels)?;
        if labels.iter().any(|&l| l > 1) || !labels.contains(&0) || !labels.contains(&1) {
            return Err(Error::InvalidArgument(
                "SVM needs labels 0 and 1, both present".into(),
            ));
        }
        if opts.c <= 0.0 {
            return Err(Error::InvalidArgument("C must be positive".into()));
        }
        let n = x.nrows();
        let c = opts.c;
        let y: Vec<f64> = labels
            .iter()
            .map(|&l| if l == 1 { 1.0 } else { -1.0 })
            .collect();
        let k = Mat::from_fn(n, n, |i, j| kernel.eval(x, i, x, j));
        let mut alpha = vec![0.0; n];
        let mut grad = vec![-1.0; n];
        let up = |a: f64, yt: f64| (yt > 0.0 && a < c) || (yt < 0.0 && a > 0.0);
        let low = |a: f64, yt: f64| (yt > 0.0 && a > 0.0) || (yt < 0.0 && a < c);
        let mut n_iter = 0;
        while n_iter < opts.max_iter {
            // Working set: i maximizes −y G over I_up; j by second-order gain over I_low.
            let mut gmax = f64::NEG_INFINITY;
            let mut i_sel = None;
            for t in 0..n {
                if up(alpha[t], y[t]) && -y[t] * grad[t] >= gmax {
                    gmax = -y[t] * grad[t];
                    i_sel = Some(t);
                }
            }
            let Some(i) = i_sel else { break };
            let mut gmax2 = f64::NEG_INFINITY;
            let mut obj_min = f64::INFINITY;
            let mut j_sel = None;
            for t in 0..n {
                if !low(alpha[t], y[t]) {
                    continue;
                }
                let yg = y[t] * grad[t];
                gmax2 = gmax2.max(yg);
                let b = gmax + yg;
                if b > 0.0 {
                    let a = k[(i, i)] + k[(t, t)] - 2.0 * k[(i, t)];
                    let a = if a > 0.0 { a } else { TAU };
                    let obj = -(b * b) / a;
                    if obj <= obj_min {
                        obj_min = obj;
                        j_sel = Some(t);
                    }
                }
            }
            if gmax + gmax2 < opts.tol {
                break;
            }
            let Some(j) = j_sel else { break };
            n_iter += 1;
            let (ai_old, aj_old) = (alpha[i], alpha[j]);
            let qij = y[i] * y[j] * k[(i, j)];
            let (qii, qjj) = (k[(i, i)], k[(j, j)]);
            if (y[i] - y[j]).abs() > 0.0 {
                let quad = qii + qjj + 2.0 * qij;
                let quad = if quad > 0.0 { quad } else { TAU };
                let delta = (-grad[i] - grad[j]) / quad;
                let diff = alpha[i] - alpha[j];
                alpha[i] += delta;
                alpha[j] += delta;
                if diff > 0.0 {
                    if alpha[j] < 0.0 {
                        alpha[j] = 0.0;
                        alpha[i] = diff;
                    }
                } else if alpha[i] < 0.0 {
                    alpha[i] = 0.0;
                    alpha[j] = -diff;
                }
                if diff > 0.0 {
                    if alpha[i] > c {
                        alpha[i] = c;
                        alpha[j] = c - diff;
                    }
                } else if alpha[j] > c {
                    alpha[j] = c;
                    alpha[i] = c + diff;
                }
            } else {
                let quad = qii + qjj - 2.0 * qij;
                let quad = if quad > 0.0 { quad } else { TAU };
                let delta = (grad[i] - grad[j]) / quad;
                let sum = alpha[i] + alpha[j];
                alpha[i] -= delta;
                alpha[j] += delta;
                if sum > c {
                    if alpha[i] > c {
                        alpha[i] = c;
                        alpha[j] = sum - c;
                    }
                } else if alpha[j] < 0.0 {
                    alpha[j] = 0.0;
                    alpha[i] = sum;
                }
                if sum > c {
                    if alpha[j] > c {
                        alpha[j] = c;
                        alpha[i] = sum - c;
                    }
                } else if alpha[i] < 0.0 {
                    alpha[i] = 0.0;
                    alpha[j] = sum;
                }
            }
            let (dai, daj) = (alpha[i] - ai_old, alpha[j] - aj_old);
            for t in 0..n {
                grad[t] += y[t] * (y[i] * k[(t, i)] * dai + y[j] * k[(t, j)] * daj);
            }
        }
        // ρ: average of y G over free vectors, else the midpoint of the feasible range.
        let (mut ub, mut lb, mut sum, mut free) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize);
        for t in 0..n {
            let yg = y[t] * grad[t];
            if alpha[t] >= c {
                if y[t] < 0.0 {
                    ub = ub.min(yg);
                } else {
                    lb = lb.max(yg);
                }
            } else if alpha[t] <= 0.0 {
                if y[t] > 0.0 {
                    ub = ub.min(yg);
                } else {
                    lb = lb.max(yg);
                }
            } else {
                free += 1;
                sum += yg;
            }
        }
        let rho = if free > 0 {
            sum / free as f64
        } else {
            f64::midpoint(ub, lb)
        };
        let support: Vec<usize> = (0..n).filter(|&t| alpha[t] > 0.0).collect();
        let support_vectors = Mat::from_fn(support.len(), x.ncols(), |s, j| x[(support[s], j)]);
        let dual_coef = support.iter().map(|&t| alpha[t] * y[t]).collect();
        Ok(Self {
            kernel,
            support,
            support_vectors,
            dual_coef,
            intercept: -rho,
            n_iter,
        })
    }

    /// `f(x) = Σ α_i y_i K(x_i, x) + b` for each row; positive means class 1.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn decision_function(&self, x: MatRef<'_>) -> Result<Vec<f64>> {
        crate::check_features(x, self.support_vectors.ncols())?;
        let sv = self.support_vectors.as_ref();
        Ok((0..x.nrows())
            .map(|r| {
                self.intercept
                    + self
                        .dual_coef
                        .iter()
                        .enumerate()
                        .map(|(s, a)| a * self.kernel.eval(sv, s, x, r))
                        .sum::<f64>()
            })
            .collect())
    }

    /// Class (0 or 1) of each row: the sign of [`Svm::decision_function`]
    /// (zero goes to class 0, as in scikit-learn).
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict(&self, x: MatRef<'_>) -> Result<Vec<usize>> {
        Ok(self
            .decision_function(x)?
            .into_iter()
            .map(|f| usize::from(f > 0.0))
            .collect())
    }

    /// Hyperplane `w · x + b = 0` of a linear SVM (Eq. 5.26), `w = Σ α_i y_i x_i`.
    ///
    /// # Errors
    ///
    /// If the kernel is not [`Kernel::Linear`].
    pub fn hyperplane(&self) -> Result<(Vec<f64>, f64)> {
        if self.kernel != Kernel::Linear {
            return Err(Error::InvalidArgument(
                "a hyperplane in input space needs the linear kernel".into(),
            ));
        }
        let w = (0..self.support_vectors.ncols())
            .map(|j| {
                self.dual_coef
                    .iter()
                    .enumerate()
                    .map(|(s, a)| a * self.support_vectors[(s, j)])
                    .sum()
            })
            .collect();
        Ok((w, self.intercept))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn hard_margin_by_hand() {
        // Separable points; the maximum-margin line is x = 1 with margin 1.
        let pts = [
            [0.0, 0.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [-1.0, 0.5],
            [3.0, 0.5],
        ];
        let x = Mat::from_fn(6, 2, |i, j| pts[i][j]);
        let y = [0, 0, 1, 1, 0, 1];
        let opts = SvmOptions {
            c: 1e6,
            tol: 1e-10,
            ..SvmOptions::default()
        };
        let svm = Svm::fit(x.as_ref(), &y, Kernel::Linear, &opts).unwrap();
        let (w, b) = svm.hyperplane().unwrap();
        assert_relative_eq!(w[0], 1.0, epsilon = 1e-8);
        assert_relative_eq!(w[1], 0.0, epsilon = 1e-8);
        assert_relative_eq!(b, -1.0, epsilon = 1e-8);
        // The support vectors lie on the margin f = ±1 (which of the four margin
        // points carry weight is not unique).
        let f = svm.decision_function(x.as_ref()).unwrap();
        assert!(
            svm.support
                .iter()
                .all(|&i| i < 4 && (f[i].abs() - 1.0).abs() < 1e-8)
        );
        let dual_sum: f64 = svm.dual_coef.iter().sum();
        assert_relative_eq!(dual_sum, 0.0, epsilon = 1e-10);
        assert_eq!(svm.predict(x.as_ref()).unwrap(), y.to_vec());
    }

    #[test]
    fn rbf_separates_a_ring() {
        // Inner points class 1, outer ring class 0: not linearly separable.
        let n = 40;
        let x = Mat::from_fn(n, 2, |i, j| {
            let r = if i % 2 == 0 { 0.5 } else { 3.0 };
            let th = i as f64 * 0.7;
            if j == 0 { r * th.cos() } else { r * th.sin() }
        });
        let y: Vec<usize> = (0..n).map(|i| usize::from(i % 2 == 0)).collect();
        let svm = Svm::fit(
            x.as_ref(),
            &y,
            Kernel::Rbf { gamma: 0.5 },
            &SvmOptions::default(),
        )
        .unwrap();
        assert_eq!(svm.predict(x.as_ref()).unwrap(), y);
        let test = Mat::from_fn(2, 2, |i, _| [0.1, 2.5][i]);
        assert_eq!(svm.predict(test.as_ref()).unwrap(), vec![1, 0]);
        assert!(svm.hyperplane().is_err());
        let poly = Kernel::Poly {
            degree: 2,
            gamma: 1.0,
            coef0: 1.0,
        };
        let p = Svm::fit(x.as_ref(), &y, poly, &SvmOptions::default()).unwrap();
        assert_eq!(p.predict(x.as_ref()).unwrap(), y);
    }
}
