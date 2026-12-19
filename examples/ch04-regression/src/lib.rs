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
    dds_examples::output_path("ch04", name)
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
