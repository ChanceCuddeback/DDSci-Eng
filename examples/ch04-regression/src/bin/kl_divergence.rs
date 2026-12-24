//! Section 4.7 (Code 4.19): KL divergence between a "true" density `f` (standard
//! normal) and three candidate models, all estimated by histograms of 10⁴ samples.
//!
//! `g₁` (a shifted, narrower Gaussian) is closest; the bimodal `g₂` and uniform `g₃`
//! are much further away.

use ch04_regression::{figure_path, randn, rng};
use rand::RngExt;
use skeg_lab::core::grid::arange;
use skeg_lab::core::stats::{histogram, trapezoid};
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::regression::kl_divergence;

fn main() -> anyhow::Result<()> {
    let n = 10_000;
    let mut r = rng(4);
    let x1 = randn(n, &mut r);
    let x2: Vec<f64> = randn(n, &mut r).iter().map(|v| 0.8 * v + 1.0).collect();
    let x3: Vec<f64> = randn(n, &mut r).iter().map(|v| 0.5 * v - 1.0).collect();
    let x4: Vec<f64> = randn(n, &mut r).iter().map(|v| 0.7 * v - 3.0).collect();
    let x5: Vec<f64> = (0..n).map(|_| 5.0 * r.random::<f64>() - 0.5).collect();

    let x = arange(-6.0, 6.01, 0.01);
    let edges = arange(-6.005, 6.01, 0.01);
    // Histogram counts plus 0.01 (so no bin is empty), normalized to unit area.
    let density = |counts: Vec<f64>| -> Vec<f64> {
        let shifted: Vec<f64> = counts.iter().map(|c| c + 0.01).collect();
        let area = trapezoid(&shifted, &x);
        shifted.iter().map(|c| c / area).collect()
    };
    let hist = |s: &[f64]| histogram(s.iter().copied(), &edges);
    let f = density(hist(&x1));
    let g1 = density(hist(&x2));
    let g2 = density(
        hist(&x3)
            .iter()
            .zip(hist(&x4))
            .map(|(a, b)| a + 0.3 * b)
            .collect(),
    );
    let g3 = density(hist(&x5));

    for (name, g) in [("g1", &g1), ("g2", &g2), ("g3", &g3)] {
        println!("I(f, {name}) = {:.4}", kl_divergence(&x, &f, g)?);
    }

    let path = figure_path("kl_divergence.png");
    Figure::new(1, 1)
        .panel_size(900, 500)
        .panel(
            LinePlot::new()
                .title("Histogram densities: truth f and models g1, g2, g3")
                .x_label("x")
                .series(Series::line(&x, &f).label("f").width(1))
                .series(Series::line(&x, &g1).label("g1").width(1))
                .series(Series::line(&x, &g2).label("g2").width(1))
                .series(Series::line(&x, &g3).label("g3").width(1)),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
