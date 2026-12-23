//! Accuracy, confusion matrices and stratified k-fold cross-validation.

use skeg_lab_core::{Error, Mat, MatRef, Result};

/// Fraction of predictions equal to the truth.
///
/// # Panics
///
/// If the slices have different lengths.
pub fn accuracy(truth: &[usize], predicted: &[usize]) -> f64 {
    assert_eq!(truth.len(), predicted.len(), "length mismatch");
    if truth.is_empty() {
        return f64::NAN;
    }
    let hits = truth.iter().zip(predicted).filter(|(a, b)| a == b).count();
    hits as f64 / truth.len() as f64
}

/// Confusion matrix `C` (`k × k`, `k` = number of classes seen in either slice):
/// `C[(i, j)]` counts samples of true class `i` predicted as class `j`, like
/// scikit-learn's `confusion_matrix` and MATLAB's `confusionmat`.
///
/// # Panics
///
/// If the slices have different lengths.
pub fn confusion_matrix(truth: &[usize], predicted: &[usize]) -> Mat {
    assert_eq!(truth.len(), predicted.len(), "length mismatch");
    let k = truth.iter().chain(predicted).max().map_or(0, |m| m + 1);
    let mut c = Mat::zeros(k, k);
    for (&t, &p) in truth.iter().zip(predicted) {
        c[(t, p)] += 1.0;
    }
    c
}

/// One cross-validation split: training and test row indices, both ascending.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fold {
    /// Rows used for fitting.
    pub train: Vec<usize>,
    /// Held-out rows.
    pub test: Vec<usize>,
}

/// Stratified k-fold splits, identical to scikit-learn's
/// `StratifiedKFold(n_splits=k, shuffle=False)` (the default of
/// `cross_val_score(..., cv=k)` for classifiers).
///
/// Classes are taken in order of first appearance; the samples, sorted by class, are
/// dealt round-robin to the folds to fix how many of each class every fold gets,
/// and then each class's samples fill the folds in order.
///
/// # Errors
///
/// If `k < 2` or `k` exceeds the number of samples.
pub fn stratified_kfold(labels: &[usize], k: usize) -> Result<Vec<Fold>> {
    let n = labels.len();
    if k < 2 || k > n {
        return Err(Error::InvalidArgument(format!(
            "need 2 ≤ k ≤ {n} folds, got {k}"
        )));
    }
    // Encode classes by first appearance.
    let mut order: Vec<usize> = Vec::new();
    for &l in labels {
        if !order.contains(&l) {
            order.push(l);
        }
    }
    let encoded: Vec<usize> = labels
        .iter()
        .map(|l| order.iter().position(|o| o == l).unwrap_or(0))
        .collect();
    let n_classes = order.len();
    let mut sorted = encoded.clone();
    sorted.sort_unstable();
    // allocation[f][c]: samples of class c in fold f (bincount(y_order[f::k])).
    let mut allocation = vec![vec![0usize; n_classes]; k];
    for (i, &c) in sorted.iter().enumerate() {
        allocation[i % k][c] += 1;
    }
    let mut test_fold = vec![0usize; n];
    #[expect(
        clippy::needless_range_loop,
        reason = "c is a class label, compared with the encoded labels"
    )]
    for c in 0..n_classes {
        let folds: Vec<usize> = (0..k)
            .flat_map(|f| std::iter::repeat_n(f, allocation[f][c]))
            .collect();
        let mut next = folds.into_iter();
        for (i, &e) in encoded.iter().enumerate() {
            if e == c {
                test_fold[i] = next.next().unwrap_or(0);
            }
        }
    }
    Ok((0..k)
        .map(|f| {
            let (test, train): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| test_fold[i] == f);
            Fold { train, test }
        })
        .collect())
}

/// The rows `idx` of `x`, in that order.
pub fn select_rows(x: MatRef<'_>, idx: &[usize]) -> Mat {
    Mat::from_fn(idx.len(), x.ncols(), |i, j| x[(idx[i], j)])
}

/// Accuracy on each held-out fold of [`stratified_kfold`], like scikit-learn's
/// `cross_val_score(model, x, labels, cv=k)`. The classification loss reported by
/// the book (`kfoldLoss`) is `1 − mean(accuracy)` when the folds have equal size.
///
/// `fit_predict(x_train, y_train, x_test)` fits a fresh model and returns its
/// predictions for `x_test`.
///
/// # Errors
///
/// From the splits or from `fit_predict`.
pub fn cross_val_accuracy<F>(
    x: MatRef<'_>,
    labels: &[usize],
    k: usize,
    mut fit_predict: F,
) -> Result<Vec<f64>>
where
    F: FnMut(MatRef<'_>, &[usize], MatRef<'_>) -> Result<Vec<usize>>,
{
    crate::check_xy(x, labels)?;
    stratified_kfold(labels, k)?
        .into_iter()
        .map(|fold| {
            let xtr = select_rows(x, &fold.train);
            let ytr: Vec<usize> = fold.train.iter().map(|&i| labels[i]).collect();
            let xte = select_rows(x, &fold.test);
            let yte: Vec<usize> = fold.test.iter().map(|&i| labels[i]).collect();
            let pred = fit_predict(xtr.as_ref(), &ytr, xte.as_ref())?;
            Ok(accuracy(&yte, &pred))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[expect(clippy::float_cmp, reason = "counts are exact")]
    #[test]
    fn confusion_and_accuracy() {
        let t = [0, 0, 1, 1, 2];
        let p = [0, 1, 1, 1, 0];
        assert!((accuracy(&t, &p) - 0.6).abs() < 1e-15);
        let c = confusion_matrix(&t, &p);
        assert_eq!(c[(0, 0)], 1.0);
        assert_eq!(c[(0, 1)], 1.0);
        assert_eq!(c[(1, 1)], 2.0);
        assert_eq!(c[(2, 0)], 1.0);
    }

    #[test]
    fn stratified_matches_sklearn() {
        // StratifiedKFold(3).split(X, [1,1,1,1,0,0,0,1,0,1]) test folds:
        // [0 1 4 5], [2 3 6], [7 8 9]... computed by hand from sklearn's algorithm:
        // classes by first appearance: 1 -> 0, 0 -> 1; counts 6 and 4.
        // y_order = [0,0,0,0,0,0,1,1,1,1]; allocation rows f: y_order[f::3]
        // f0: idx 0,3,6,9 -> [2,2]; f1: 1,4,7 -> [2,1]; f2: 2,5,8 -> [2,1].
        let y = [1, 1, 1, 1, 0, 0, 0, 1, 0, 1];
        let folds = stratified_kfold(&y, 3).unwrap();
        // Class "1" (encoded 0) at rows 0,1,2,3,7,9 -> folds 0,0,1,1,2,2.
        // Class "0" (encoded 1) at rows 4,5,6,8 -> folds 0,0,1,2.
        assert_eq!(folds[0].test, vec![0, 1, 4, 5]);
        assert_eq!(folds[1].test, vec![2, 3, 6]);
        assert_eq!(folds[2].test, vec![7, 8, 9]);
        assert_eq!(folds[0].train, vec![2, 3, 6, 7, 8, 9]);
    }
}
