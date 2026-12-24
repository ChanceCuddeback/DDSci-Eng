//! Section 7.1 (Fig. 7.2): attracting sets of the logistic map `x ↦ β x (1 − x)`
//! (`CH07_SEC01_SimulateLogistic`).
//!
//! For each `β`, iterate from `x = 0.5` for 1000 steps and keep the last 100 iterates,
//! stopping early once the orbit returns within `0.001` of the iterate 100 steps from
//! the end (a periodic orbit has been traced). Past `β ≈ 3` the fixed point splits
//! into a period-2 orbit, then 4, 8, …, and chaos sets in near `β ≈ 3.57`.
//!
//! The book and notebook draw `β` downward on the vertical axis; here `β` runs along
//! the horizontal axis, the usual bifurcation-diagram layout. The notebook steps `β` by
//! 0.00025; this uses 0.001 over the full range and 0.00025 for the zoom, which keeps
//! the number of markers manageable.
//!
//! Run: `cargo run --release -p ch07-dynamics --bin logistic_map`

use ch07_dynamics::figure_path;
use skeg_lab::dynamics::systems::logistic;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Series};

/// `(β, x)` pairs of the attracting set for `β = start, start + step, … < end`.
fn attracting_set(start: f64, end: f64, step: f64) -> (Vec<f64>, Vec<f64>) {
    let (n_iter, n_plot) = (1000, 100);
    let (mut betas, mut xs) = (Vec::new(), Vec::new());
    let count = ((end - start) / step).round() as usize;
    for k in 0..count {
        let beta = start + k as f64 * step;
        let mut x = 0.5;
        let mut xss = f64::NAN;
        for i in 0..n_iter {
            x = logistic(beta, x);
            if i == n_iter - n_plot {
                xss = x;
            }
            if i > n_iter - n_plot {
                betas.push(beta);
                xs.push(x);
                if (x - xss).abs() < 0.001 {
                    break;
                }
            }
        }
    }
    (betas, xs)
}

fn main() -> anyhow::Result<()> {
    let panel = |(b, x): (Vec<f64>, Vec<f64>), title: &str, lo: f64| {
        println!("{title}: {} points", b.len());
        LinePlot::new()
            .title(title.to_string())
            .x_label("β")
            .y_label("x")
            .x_range(lo, 4.0)
            .y_range(0.0, 1.0)
            .series(Series::points(&b, &x).color(RGBColor(0, 0, 0)).width(1))
    };
    let path = figure_path("logistic_map.png");
    Figure::new(1, 2)
        .panel_size(700, 560)
        .panel(panel(attracting_set(1.0, 4.0, 0.001), "Logistic map", 1.0))
        .panel(panel(attracting_set(3.45, 4.0, 0.000_25), "Detail", 3.45))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
