//! Section 2.1: the Gibbs phenomenon (Fig. 2.6).
//!
//! Partial Fourier sums of a square wave overshoot each jump by about 9% of the
//! jump height, no matter how many terms are kept; the overshoot only narrows.
//!
//! Run: `cargo run -p ch02-fourier --bin gibbs`

use ch02_fourier::{figure_path, square_wave};
use skeg_lab::plot::plotters::style::BLACK;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::spectral::FourierSeries;

fn main() -> anyhow::Result<()> {
    let sq = square_wave(2.0 * std::f64::consts::PI);
    let fs = FourierSeries::from_samples(&sq.x, &sq.f, sq.period, 100);

    let orders = [5, 20, 100];
    let mut plot = LinePlot::new()
        .title("Square wave and partial Fourier sums")
        .x_label("x")
        .y_range(-0.2, 1.25)
        .series(Series::line(&sq.x, &sq.f).label("f").color(BLACK).width(3));
    for &k in &orders {
        let s = fs.partial_sum(&sq.x, k);
        let peak = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!(
            "K = {k:>3}: max = {peak:.4} (overshoot {:.1}% of the jump)",
            100.0 * (peak - 1.0)
        );
        plot = plot.series(Series::line(&sq.x, &s).label(format!("K = {k}")).width(1));
    }

    // Zoom on the jump at x = π/2.
    let mut zoom = LinePlot::new()
        .title("Near the jump: the overshoot narrows but stays ~9%")
        .x_label("x")
        .x_range(1.2, 2.0)
        .y_range(0.8, 1.15)
        .series(Series::line(&sq.x, &sq.f).color(BLACK).width(3));
    for &k in &orders {
        zoom = zoom.series(
            Series::line(&sq.x, &fs.partial_sum(&sq.x, k))
                .label(format!("K = {k}"))
                .width(2),
        );
    }

    let path = figure_path("gibbs.png");
    Figure::new(2, 1)
        .panel_size(900, 400)
        .panel(plot)
        .panel(zoom)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
