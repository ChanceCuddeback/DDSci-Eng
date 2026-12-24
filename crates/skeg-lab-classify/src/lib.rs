//! Clustering and classification (Brunton & Kutz, *Data-Driven Science and
//! Engineering*, 1st ed., Ch. 5).
//!
//! **Data convention.** Every routine takes a data matrix `X` of size `n × d` with
//! one **observation per row** and one feature per column, like scikit-learn, the
//! book's `fitcsvm`/`fitctree`/`classify` calls and `skeg_lab_decomp::Pca`.
//! Class labels are `usize` class indices `0, 1, …, k − 1`; map the book's `±1`
//! labels (dog = `+1`, cat = `−1`) to indices with [`labels_from_signs`].
//!
//! | Module | Book section | Contents |
//! |---|---|---|
//! | [`kmeans`] | 5.3 | Lloyd's algorithm from given centers, k-means++ seeding, restarts |
//! | [`hierarchy`] | 5.4 | distances (`pdist`), agglomerative linkage (SciPy's `Z` matrix), dendrogram coordinates, flat clusters |
//! | [`gmm`] | 5.5 | Gaussian mixture models fitted by EM (full or diagonal covariances), AIC/BIC |
//! | [`discriminant`] | 5.6 | linear and quadratic discriminant analysis, Fisher's direction (Eq. 5.25) |
//! | [`svm`] | 5.7 | soft-margin SVM by SMO with linear, RBF and polynomial kernels |
//! | [`tree`] | 5.8 | CART classification trees (Gini), feature importances, random forests |
//! | [`metrics`] | | accuracy, confusion matrices, stratified k-fold cross-validation |
//!
//! Where the algorithms have a deterministic reference implementation they follow
//! it exactly, so results agree with Python to rounding given the same inputs: k-means
//! is scikit-learn's Lloyd iteration, linkage and dendrograms are SciPy's, EM is
//! scikit-learn's `GaussianMixture` loop, LDA/QDA are MATLAB's `classify` (whose
//! covariance normalization differs from scikit-learn's; see [`discriminant`]), the
//! SVM solves libsvm's dual, trees follow scikit-learn's best-split CART, and the
//! cross-validation folds are scikit-learn's `StratifiedKFold`.
//!

pub mod discriminant;
pub mod gmm;
pub mod hierarchy;
pub mod kmeans;
pub mod metrics;
pub mod svm;
pub mod tree;

mod small;

pub use discriminant::{Lda, Qda, fisher_direction};
pub use gmm::{CovarianceType, GaussianMixture, GmmOptions};
pub use hierarchy::{Dendrogram, Linkage, Metric, fcluster_distance, linkage, pdist};
pub use kmeans::{KMeans, KMeansOptions};
pub use metrics::{accuracy, confusion_matrix, cross_val_accuracy, stratified_kfold};
pub use svm::{Kernel, Svm, SvmOptions};
pub use tree::{DecisionTree, RandomForest, TreeOptions};

use skeg_lab_core::{Error, MatRef, Result};

/// Map `±1` labels to class indices: `−1 → 0`, `+1 → 1` (scikit-learn sorts the
/// classes, so index 1 is the positive class in both).
///
/// # Panics
///
/// If a label is neither `1` nor `−1`.
pub fn labels_from_signs(signs: &[i32]) -> Vec<usize> {
    signs
        .iter()
        .map(|&s| match s {
            1 => 1,
            -1 => 0,
            _ => panic!("label {s} is not ±1"),
        })
        .collect()
}

/// Inverse of [`labels_from_signs`]: `0 → −1`, anything else `→ +1`.
pub fn signs_from_labels(labels: &[usize]) -> Vec<i32> {
    labels
        .iter()
        .map(|&l| if l == 0 { -1 } else { 1 })
        .collect()
}

/// Number of classes, `max(label) + 1`.
pub(crate) fn n_classes(labels: &[usize]) -> usize {
    labels.iter().max().map_or(0, |m| m + 1)
}

/// Check that `labels` has one entry per row of `x` and that there are samples.
pub(crate) fn check_xy(x: MatRef<'_>, labels: &[usize]) -> Result<()> {
    if x.nrows() != labels.len() {
        return Err(Error::Dimension(format!(
            "{} rows but {} labels",
            x.nrows(),
            labels.len()
        )));
    }
    if x.nrows() == 0 {
        return Err(Error::InvalidArgument("no samples".into()));
    }
    Ok(())
}

/// Check that test data has `d` columns.
pub(crate) fn check_features(x: MatRef<'_>, d: usize) -> Result<()> {
    if x.ncols() == d {
        Ok(())
    } else {
        Err(Error::Dimension(format!(
            "{} features, model was fitted with {d}",
            x.ncols()
        )))
    }
}

/// Index of the largest entry (first one on ties, like `np.argmax`).
pub(crate) fn argmax(v: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, x) in v.into_iter().enumerate() {
        if x > best.1 {
            best = (i, x);
        }
    }
    best.0
}
