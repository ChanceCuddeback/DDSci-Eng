//! Shared setup for the Chapter 8 inverted-pendulum-on-a-cart examples (Section 8.7).

use std::f64::consts::PI;

use dds::Mat;
use dds::dynamics::systems::CartPendulum;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;

/// The book's parameters (Fig. 8.12): m = 1, M = 5, L = 2, g = −10, δ = 1.
pub fn cart() -> CartPendulum {
    CartPendulum::default()
}

/// Linear model `(A, B)` about the up (`θ = π`) or down (`θ = 0`) fixed point.
///
/// By default this is Eq. 8.68 as printed in the book, so results match its figures
/// and the reference notebooks. Pass `--exact` on the command line to use the true
/// Jacobian instead (the book has a sign error in `A[1,2]` for the up position).
pub fn linear_model(up: bool) -> (Mat, Mat) {
    if exact_requested() {
        cart().linear_model(up)
    } else {
        cart().book_linear_model(up)
    }
}

/// Whether `--exact` was passed.
pub fn exact_requested() -> bool {
    std::env::args().any(|a| a == "--exact")
}

/// Upright fixed point with the cart at `x`.
pub fn upright(x: f64) -> [f64; 4] {
    [x, 0.0, PI, 0.0]
}

/// `rows × cols` standard normal samples from a seeded RNG (reproducible figures).
pub fn randn(rows: usize, cols: usize, rng: &mut StdRng) -> Mat {
    Mat::from_fn(rows, cols, |_, _| rng.sample::<f64, _>(StandardNormal))
}

/// Seeded RNG, so every run draws the same noise.
pub fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// Every `k`-th element, to thin long trajectories before plotting.
pub fn every<T: Copy>(v: &[T], k: usize) -> Vec<T> {
    v.iter().step_by(k).copied().collect()
}

/// `u = −K (x − w_r)` for a single-input gain `K` (1 × n).
pub fn feedback(k: &Mat, x: &[f64], wr: &[f64]) -> f64 {
    -k.row(0)
        .iter()
        .zip(x.iter().zip(wr))
        .map(|(kj, (xj, rj))| kj * (xj - rj))
        .sum::<f64>()
}

/// Plot labels for the cart-pendulum state `[x, ẋ, θ, θ̇]`.
pub const STATE_LABELS: [&str; 4] = ["x", "v", "θ", "ω"];

/// Output figure path, with an `_exact` suffix when `--exact` is used so the two
/// variants can be compared side by side.
pub fn figure_path(name: &str) -> std::path::PathBuf {
    let file = if exact_requested() {
        format!("{name}_exact.png")
    } else {
        format!("{name}.png")
    };
    dds_examples::output_path("ch08", &file)
}

/// Compact formatting for eigenvalue lists: `[-2.4311, -1.0000 ± 0.5000i, …]`.
pub fn fmt_eigs(ev: &[dds::core::C64]) -> String {
    let mut parts = Vec::new();
    let mut i = 0;
    while i < ev.len() {
        let l = ev[i];
        if l.im.abs() < 1e-12 {
            parts.push(format!("{:.4}", l.re));
            i += 1;
        } else {
            parts.push(format!("{:.4} ± {:.4}i", l.re, l.im.abs()));
            // Conjugate pairs are adjacent after sorting; skip the partner.
            i += if ev.get(i + 1).is_some_and(|m| (m.re - l.re).abs() < 1e-9) {
                2
            } else {
                1
            };
        }
    }
    format!("[{}]", parts.join(", "))
}
