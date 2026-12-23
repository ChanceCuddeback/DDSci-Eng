//! Shared setup for the Chapter 8 examples: the inverted pendulum on a cart
//! (Section 8.7) and frequency-domain plotting helpers (Section 8.8).

use std::f64::consts::PI;

use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use skeg_lab::Mat;
use skeg_lab::control::Bode;
use skeg_lab::dynamics::systems::CartPendulum;
use skeg_lab::plot::{LinePlot, Series};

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
    skeg_lab_examples::output_path("ch08", &file)
}

/// Compact formatting for eigenvalue lists: `[-2.4311, -1.0000 ± 0.5000i, …]`.
pub fn fmt_eigs(ev: &[skeg_lab::core::C64]) -> String {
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

/// Magnitude (dB) and phase (degrees) panels of a Bode diagram on a log
/// frequency axis, one series per `(label, data)` pair (empty label: no legend).
pub fn bode_panels(title: &str, curves: &[(&str, &Bode)]) -> (LinePlot, LinePlot) {
    let mut mag = LinePlot::new()
        .title(title)
        .y_label("Magnitude (dB)")
        .log_x(true);
    let mut phase = LinePlot::new()
        .x_label("Frequency (rad/s)")
        .y_label("Phase (deg)")
        .log_x(true);
    for &(label, b) in curves {
        let (mut m, mut p) = (
            Series::line(&b.omega, &b.mag_db),
            Series::line(&b.omega, &b.phase_deg),
        );
        if !label.is_empty() {
            m = m.label(label);
            p = p.label(label);
        }
        mag = mag.series(m);
        phase = phase.series(p);
    }
    (mag, phase)
}

/// Matrix rows, one per line, with a name: `A = [ -1.0000  -2.0000 ]`.
pub fn fmt_mat(name: &str, m: &Mat) -> String {
    let pad = " ".repeat(name.len() + 3);
    (0..m.nrows())
        .map(|i| {
            let row: Vec<String> = (0..m.ncols())
                .map(|j| format!("{:8.4}", m[(i, j)]))
                .collect();
            let lead = if i == 0 {
                format!("{name} = ")
            } else {
                pad.clone()
            };
            format!("{lead}[{} ]", row.join(" "))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Split a curve into the pieces that lie inside `x_range × y_range`, so a
/// Nyquist plot that runs off to infinity is drawn without chords across the
/// panel.
pub fn clip_segments(
    x: &[f64],
    y: &[f64],
    x_range: (f64, f64),
    y_range: (f64, f64),
) -> Vec<(Vec<f64>, Vec<f64>)> {
    let inside = |a: f64, b: f64| {
        (x_range.0..=x_range.1).contains(&a) && (y_range.0..=y_range.1).contains(&b)
    };
    let mut out: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut current = (Vec::new(), Vec::new());
    for (&a, &b) in x.iter().zip(y) {
        if inside(a, b) {
            current.0.push(a);
            current.1.push(b);
        } else if !current.0.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if current.0.len() > 1 {
        out.push(current);
    }
    out.retain(|s| s.0.len() > 1);
    out
}
