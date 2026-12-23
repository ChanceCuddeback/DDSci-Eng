//! Loss functions: mean squared error and categorical cross-entropy.
//!
//! Network outputs and targets are `outputs × samples` (samples as columns). Both
//! losses are means over the batch, with Keras' conventions, so a loss value does not
//! depend on the batch size.

use skeg_lab_core::{Mat, MatRef};

/// Probabilities are clipped to `[ε, 1 − ε]` before the logarithm of
/// [`Loss::CrossEntropy`], with Keras' `ε = 10⁻⁷`. The gradient is zero where the
/// clip is active.
pub const CROSS_ENTROPY_EPS: f64 = 1e-7;

/// A training objective comparing network outputs `Y` with targets `T`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Loss {
    /// `L = (1 / (m N)) Σ_ij (y_ij − t_ij)²` over all `m × N` entries: the mean
    /// squared error of Keras' `mse` and MATLAB's `mse` performance function, and
    /// Eq. 6.25 divided by the number of entries.
    #[default]
    Mse,
    /// `L = −(1 / N) Σ_ij t_ij log y_ij` for one-hot (or probability) targets and
    /// softmax outputs: Keras' `categorical_crossentropy`, MATLAB's `crossentropy`.
    CrossEntropy,
}

impl Loss {
    /// The loss value.
    ///
    /// # Panics
    ///
    /// If `y` and `t` have different shapes.
    pub fn value(self, y: MatRef<'_>, t: MatRef<'_>) -> f64 {
        check(y, t);
        let (m, n) = (y.nrows(), y.ncols());
        let mut s = 0.0;
        for j in 0..n {
            for i in 0..m {
                s += match self {
                    Self::Mse => (y[(i, j)] - t[(i, j)]).powi(2),
                    Self::CrossEntropy => -t[(i, j)] * clip(y[(i, j)]).ln(),
                };
            }
        }
        match self {
            Self::Mse => s / (m * n) as f64,
            Self::CrossEntropy => s / n as f64,
        }
    }

    /// `∂L/∂Y`, the seed of backpropagation.
    ///
    /// # Panics
    ///
    /// If `y` and `t` have different shapes.
    pub fn gradient(self, y: MatRef<'_>, t: MatRef<'_>) -> Mat {
        check(y, t);
        let (m, n) = (y.nrows(), y.ncols());
        match self {
            Self::Mse => {
                let c = 2.0 / (m * n) as f64;
                Mat::from_fn(m, n, |i, j| c * (y[(i, j)] - t[(i, j)]))
            }
            Self::CrossEntropy => Mat::from_fn(m, n, |i, j| {
                let p = y[(i, j)];
                if (CROSS_ENTROPY_EPS..=1.0 - CROSS_ENTROPY_EPS).contains(&p) {
                    -t[(i, j)] / (n as f64 * p)
                } else {
                    0.0
                }
            }),
        }
    }
}

fn clip(p: f64) -> f64 {
    p.clamp(CROSS_ENTROPY_EPS, 1.0 - CROSS_ENTROPY_EPS)
}

fn check(y: MatRef<'_>, t: MatRef<'_>) {
    assert_eq!(
        (y.nrows(), y.ncols()),
        (t.nrows(), t.ncols()),
        "outputs and targets differ in shape"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn fd_check(loss: Loss, y: &Mat, t: &Mat) {
        let g = loss.gradient(y.as_ref(), t.as_ref());
        let h = 1e-7;
        for i in 0..y.nrows() {
            for j in 0..y.ncols() {
                let (mut yp, mut ym) = (y.clone(), y.clone());
                yp[(i, j)] += h;
                ym[(i, j)] -= h;
                let fd = (loss.value(yp.as_ref(), t.as_ref())
                    - loss.value(ym.as_ref(), t.as_ref()))
                    / (2.0 * h);
                assert_abs_diff_eq!(g[(i, j)], fd, epsilon = 1e-7);
            }
        }
    }

    #[test]
    fn mse_value_and_gradient() {
        let y = Mat::from_fn(2, 3, |i, j| (i + 2 * j) as f64 * 0.3);
        let t = Mat::from_fn(2, 3, |i, j| (i * j) as f64 * 0.1);
        let direct: f64 = (0..2)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| (y[(i, j)] - t[(i, j)]).powi(2))
            .sum::<f64>()
            / 6.0;
        assert_abs_diff_eq!(
            Loss::Mse.value(y.as_ref(), t.as_ref()),
            direct,
            epsilon = 1e-15
        );
        fd_check(Loss::Mse, &y, &t);
    }

    #[test]
    fn cross_entropy_value_and_gradient() {
        // Column-stochastic outputs, one-hot targets.
        let y = Mat::from_fn(3, 2, |i, j| [[0.2, 0.5], [0.3, 0.1], [0.5, 0.4]][i][j]);
        let t = Mat::from_fn(3, 2, |i, j| f64::from(u8::from(i == 2 * j)));
        let want = -(0.2f64.ln() + 0.4f64.ln()) / 2.0;
        assert_abs_diff_eq!(
            Loss::CrossEntropy.value(y.as_ref(), t.as_ref()),
            want,
            epsilon = 1e-15
        );
        fd_check(Loss::CrossEntropy, &y, &t);
    }

    #[test]
    fn cross_entropy_clips_zero_probabilities() {
        let y = Mat::from_fn(2, 1, |i, _| if i == 0 { 0.0 } else { 1.0 });
        let t = Mat::from_fn(2, 1, |i, _| if i == 0 { 1.0 } else { 0.0 });
        let v = Loss::CrossEntropy.value(y.as_ref(), t.as_ref());
        assert_abs_diff_eq!(v, -CROSS_ENTROPY_EPS.ln(), epsilon = 1e-12);
        assert!(Loss::CrossEntropy.gradient(y.as_ref(), t.as_ref())[(0, 0)] == 0.0);
    }
}
