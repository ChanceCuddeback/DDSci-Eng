//! Data helpers: one-hot targets, class predictions, accuracy and confusion
//! matrices, column selection, and MATLAB's `mapminmax` input scaling.

use skeg_lab_core::{Mat, MatRef};

/// One-hot targets: column `j` has a 1 in row `labels[j]` (`classes × N`), the
/// output layout of Eq. 6.12.
///
/// # Panics
///
/// If a label is `≥ classes`.
pub fn one_hot(labels: &[usize], classes: usize) -> Mat {
    assert!(labels.iter().all(|&l| l < classes), "label out of range");
    Mat::from_fn(classes, labels.len(), |i, j| {
        f64::from(u8::from(labels[j] == i))
    })
}

/// Index of the largest entry of each column (MATLAB's `vec2ind`, `NumPy`'s
/// `argmax(axis=0)`); the first one wins ties.
pub fn argmax_columns(y: MatRef<'_>) -> Vec<usize> {
    (0..y.ncols())
        .map(|j| (0..y.nrows()).fold(0, |best, i| if y[(i, j)] > y[(best, j)] { i } else { best }))
        .collect()
}

/// Fraction of equal entries.
///
/// # Panics
///
/// If the slices differ in length.
pub fn accuracy(predicted: &[usize], truth: &[usize]) -> f64 {
    assert_eq!(predicted.len(), truth.len(), "length mismatch");
    if truth.is_empty() {
        return 0.0;
    }
    let hits = predicted.iter().zip(truth).filter(|(p, t)| p == t).count();
    hits as f64 / truth.len() as f64
}

/// `classes × classes` counts: entry `[p][t]` is the number of samples of true
/// class `t` predicted as `p` (MATLAB's `plotconfusion` layout: output class by row,
/// target class by column).
///
/// # Panics
///
/// If the slices differ in length or a class is `≥ classes`.
pub fn confusion_matrix(predicted: &[usize], truth: &[usize], classes: usize) -> Vec<Vec<usize>> {
    assert_eq!(predicted.len(), truth.len(), "length mismatch");
    let mut m = vec![vec![0; classes]; classes];
    for (&p, &t) in predicted.iter().zip(truth) {
        m[p][t] += 1;
    }
    m
}

/// The columns `idx` of `x`, in that order.
///
/// # Panics
///
/// If an index is out of range.
pub fn select_columns(x: MatRef<'_>, idx: &[usize]) -> Mat {
    Mat::from_fn(x.nrows(), idx.len(), |i, j| x[(i, idx[j])])
}

/// Row-wise affine scaling of features to `[-1, 1]` (MATLAB's `mapminmax`, which
/// `feedforwardnet` and `patternnet` apply to inputs and outputs by default).
/// Rows that are constant in the fitting data map to 0.
#[derive(Clone, Debug, PartialEq)]
pub struct MinMaxScaler {
    min: Vec<f64>,
    max: Vec<f64>,
}

impl MinMaxScaler {
    /// Record each row's minimum and maximum over the columns of `x`.
    pub fn fit(x: MatRef<'_>) -> Self {
        let (min, max) = (0..x.nrows())
            .map(|i| {
                (0..x.ncols()).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), j| {
                    (lo.min(x[(i, j)]), hi.max(x[(i, j)]))
                })
            })
            .unzip();
        Self { min, max }
    }

    /// `2 (x − min) / (max − min) − 1`, row by row.
    ///
    /// # Panics
    ///
    /// If `x` has a different number of rows than the fitting data.
    pub fn transform(&self, x: MatRef<'_>) -> Mat {
        assert_eq!(x.nrows(), self.min.len(), "row count mismatch");
        Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
            let span = self.max[i] - self.min[i];
            if span > 0.0 {
                2.0 * (x[(i, j)] - self.min[i]) / span - 1.0
            } else {
                0.0
            }
        })
    }

    /// The inverse map (constant rows return their constant).
    ///
    /// # Panics
    ///
    /// If `y` has a different number of rows than the fitting data.
    pub fn inverse_transform(&self, y: MatRef<'_>) -> Mat {
        assert_eq!(y.nrows(), self.min.len(), "row count mismatch");
        Mat::from_fn(y.nrows(), y.ncols(), |i, j| {
            let span = self.max[i] - self.min[i];
            self.min[i] + (y[(i, j)] + 1.0) * span / 2.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn one_hot_and_argmax_round_trip() {
        let labels = [2, 0, 1, 2];
        let t = one_hot(&labels, 3);
        assert_eq!(argmax_columns(t.as_ref()), labels);
        assert_abs_diff_eq!(accuracy(&[2, 0, 0, 2], &labels), 0.75);
        let c = confusion_matrix(&[2, 0, 0, 2], &labels, 3);
        assert_eq!(c, vec![vec![1, 1, 0], vec![0, 0, 0], vec![0, 0, 2]]);
    }

    #[test]
    fn min_max_scaler_round_trip() {
        let x = Mat::from_fn(3, 4, |i, j| {
            if i == 2 {
                5.0
            } else {
                (i + 1) as f64 * j as f64
            }
        });
        let s = MinMaxScaler::fit(x.as_ref());
        let y = s.transform(x.as_ref());
        assert_abs_diff_eq!(y[(0, 0)], -1.0);
        assert_abs_diff_eq!(y[(1, 3)], 1.0);
        assert_abs_diff_eq!(y[(2, 1)], 0.0);
        let back = s.inverse_transform(y.as_ref());
        for i in 0..3 {
            for j in 0..4 {
                assert_abs_diff_eq!(back[(i, j)], x[(i, j)], epsilon = 1e-12);
            }
        }
    }
}
