//! Shared data for the Chapter 4 examples.

/// Sample points `x = 1, …, 10` of the line-fitting example (Code 4.1).
pub fn line_data_x() -> Vec<f64> {
    (1..=10).map(f64::from).collect()
}

/// Data for the line-fitting example: with the outlier `y₄ = 3.5` (Fig. 4.1b) or
/// without it (Fig. 4.1a, `y₄ = 0.7`).
pub fn line_data_y(outlier: bool) -> Vec<f64> {
    let y4 = if outlier { 3.5 } else { 0.7 };
    vec![0.2, 0.5, 0.3, y4, 1.0, 1.5, 1.8, 2.0, 2.3, 2.2]
}

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;

/// `output/ch04/<name>`.
pub fn figure_path(name: &str) -> std::path::PathBuf {
    skeg_lab_examples::output_path("ch04", name)
}

/// Seeded RNG, so every run draws the same noise.
pub fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// `n` standard normal samples.
pub fn randn(n: usize, rng: &mut StdRng) -> Vec<f64> {
    (0..n)
        .map(|_| rng.sample::<f64, _>(StandardNormal))
        .collect()
}

/// `rows × cols` matrix of uniform samples on `[0, 1)` (`np.random.rand`).
pub fn rand_mat(rows: usize, cols: usize, rng: &mut StdRng) -> skeg_lab::Mat {
    skeg_lab::Mat::from_fn(rows, cols, |_, _| rng.random::<f64>())
}

/// Bin centers and counts of an equal-width histogram over the data range
/// (`plt.hist(values, bins)`).
///
/// # Panics
///
/// If `bins` is zero.
pub fn histogram_bars(values: &[f64], bins: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(bins > 0, "need at least one bin");
    let (lo, hi) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let (lo, hi) = if hi > lo {
        (lo, hi)
    } else {
        (lo - 0.5, lo + 0.5)
    };
    let edges = skeg_lab::core::grid::linspace(lo, hi, bins + 1);
    let counts = skeg_lab::core::stats::histogram(values.iter().copied(), &edges);
    let centers = edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    (centers, counts)
}

/// `‖a − b‖₂ / ‖a‖₂`, the error measure of Sections 4.4–4.6.
///
/// # Panics
///
/// If the lengths differ.
pub fn rel_error(truth: &[f64], approx: &[f64]) -> f64 {
    assert_eq!(truth.len(), approx.len(), "lengths differ");
    let num: f64 = truth.iter().zip(approx).map(|(t, a)| (t - a).powi(2)).sum();
    let den: f64 = truth.iter().map(|t| t * t).sum();
    (num / den).sqrt()
}

/// Least-squares coefficients `Φ⁺ f` by the pseudoinverse (MATLAB's `pinv`).
///
/// # Panics
///
/// If the SVD fails or the shapes disagree.
pub fn pinv_fit(phi: skeg_lab::MatRef<'_>, f: &[f64]) -> Vec<f64> {
    let fm = skeg_lab::Mat::from_fn(f.len(), 1, |i, _| f[i]);
    let coef = skeg_lab::core::linalg::pinv(phi).expect("SVD converges") * fm;
    coef.col(0).iter().copied().collect()
}

/// `Φ c` as a vector.
pub fn apply(phi: skeg_lab::MatRef<'_>, c: &[f64]) -> Vec<f64> {
    (0..phi.nrows())
        .map(|i| (0..phi.ncols()).map(|j| phi[(i, j)] * c[j]).sum())
        .collect()
}
