//! Section 3.5: robust regression with the L1 norm (Fig. 3.11).
//!
//! One outlier drags the least-squares slope far from the true line, because
//! squaring weights large residuals heavily. Least absolute deviations (minimizing
//! the L1 norm of the residual) ignores it.
//!
//! Run: `cargo run -p ch03-sparsity --bin robust_regression`

use ch03_sparsity::{figure_path, randn, rng};
use rand::RngExt;
use skeg_lab::Mat;
use skeg_lab::core::grid::arange;
use skeg_lab::core::linalg::solve_lstsq;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab::sparse::{AdmmOptions, l1_regression};

fn slope_ls(x: &[f64], b: &[f64]) -> f64 {
    let a = Mat::from_fn(x.len(), 1, |i, _| x[i]);
    let bm = Mat::from_fn(b.len(), 1, |i, _| b[i]);
    solve_lstsq(a.as_ref(), bm.as_ref())[(0, 0)]
}

fn main() -> anyhow::Result<()> {
    let mut r = rng(25);
    let mut x: Vec<f64> = (0..25).map(|_| 4.0 * (r.random::<f64>() - 0.5)).collect();
    x.sort_by(f64::total_cmp);
    let noise = randn(x.len(), &mut r);
    let mut b: Vec<f64> = x
        .iter()
        .zip(&noise)
        .map(|(x, e)| 0.9 * x + 0.1 * e)
        .collect();
    let a_true = slope_ls(&x, &b);
    *b.last_mut().expect("25 points") = -5.5;
    let a_corrupt = slope_ls(&x, &b);
    let a = Mat::from_fn(x.len(), 1, |i, _| x[i]);
    let fit = l1_regression(a.as_ref(), &b, &AdmmOptions::default())?;
    let a_l1 = fit.x[0];
    println!("slope: least squares {a_true:.4} without the outlier, {a_corrupt:.4} with it");
    println!(
        "slope: L1 {a_l1:.4} with the outlier (certified optimal: {})",
        fit.certified
    );

    let grid = arange(-2.0, 2.0, 0.01);
    let line = |s: f64| grid.iter().map(|g| s * g).collect::<Vec<_>>();
    let k = x.len() - 1;
    let plot = LinePlot::new()
        .title("Robust regression")
        .series(Series::points(&x[..k], &b[..k]).color(PALETTE[0]).width(5))
        .series(
            Series::points(&x[k..], &b[k..])
                .color(PALETTE[1])
                .width(5)
                .label("outlier"),
        )
        .series(
            Series::line(&grid, &line(a_true))
                .dashed()
                .color(skeg_lab::plot::plotters::style::BLACK)
                .label("L2, no outlier"),
        )
        .series(
            Series::line(&grid, &line(a_corrupt))
                .dashed()
                .color(PALETTE[1])
                .label("L2"),
        )
        .series(
            Series::line(&grid, &line(a_l1))
                .dashed()
                .color(PALETTE[0])
                .label("L1"),
        );
    let path = figure_path("robust_regression.png");
    Figure::new(1, 1)
        .panel_size(640, 640)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
