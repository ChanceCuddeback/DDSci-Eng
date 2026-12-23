//! Cross-validation helpers (Section 4.6).

use skeg_lab_core::{Mat, MatRef};

/// One train/test split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fold {
    /// Indices used for fitting.
    pub train: Vec<usize>,
    /// Held-out indices.
    pub test: Vec<usize>,
}

/// Split `0..n` into `k` contiguous folds (scikit-learn's `KFold(k)` without
/// shuffling: the first `n mod k` folds hold one extra sample). Shuffle the data
/// first if its order carries structure.
///
/// # Panics
///
/// If `k < 2` or `k > n`.
pub fn kfold(n: usize, k: usize) -> Vec<Fold> {
    assert!(k >= 2 && k <= n, "need 2 ≤ k ≤ n, got k = {k}, n = {n}");
    let (base, extra) = (n / k, n % k);
    let mut start = 0;
    (0..k)
        .map(|f| {
            let len = base + usize::from(f < extra);
            let test: Vec<usize> = (start..start + len).collect();
            let train = (0..start).chain(start + len..n).collect();
            start += len;
            Fold { train, test }
        })
        .collect()
}

/// The rows `idx` of `a`, in order.
///
/// # Panics
///
/// If an index is out of range.
pub fn select_rows(a: MatRef<'_>, idx: &[usize]) -> Mat {
    Mat::from_fn(idx.len(), a.ncols(), |i, j| a[(idx[i], j)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_partition_like_sklearn() {
        let folds = kfold(10, 3);
        let sizes: Vec<usize> = folds.iter().map(|f| f.test.len()).collect();
        assert_eq!(sizes, [4, 3, 3]);
        assert_eq!(folds[1].test, [4, 5, 6]);
        assert_eq!(folds[1].train, [0, 1, 2, 3, 7, 8, 9]);
        let mut all: Vec<usize> = folds.iter().flat_map(|f| f.test.clone()).collect();
        all.sort_unstable();
        assert_eq!(all, (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn select_rows_picks_in_order() {
        let a = Mat::from_fn(4, 2, |i, j| (10 * i + j) as f64);
        let s = select_rows(a.as_ref(), &[3, 0]);
        assert_eq!(
            s.col(1).iter().map(|&v| v as i32).collect::<Vec<_>>(),
            [31, 1]
        );
        assert_eq!(
            s.col(0).iter().map(|&v| v as i32).collect::<Vec<_>>(),
            [30, 0]
        );
    }
}
