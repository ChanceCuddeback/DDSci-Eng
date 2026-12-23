//! Fig. 4.1 (Code 4.1): line fits minimizing the E∞, E₁ and E₂ errors, by
//! Nelder–Mead as in the book's `fminsearch` code, without and with an outlier.
//!
//! The outlier drags the E∞ fit most and the E₁ fit least: least squares is not
//! robust, which motivates the robust regressions of Section 4.4.

use ch04_regression::{figure_path, line_data_x, line_data_y};
use skeg_lab::core::grid::arange;
use skeg_lab::plot::plotters::style::RED;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::regression::{FitNorm, NelderMeadOptions, line_fit};

fn main() -> anyhow::Result<()> {
    let x = line_data_x();
    let xf = arange(0.0, 11.0, 0.1);
    let mut fig = Figure::new(1, 2).panel_size(650, 480);
    for (outlier, title) in [(false, "(a) clean data"), (true, "(b) one outlier")] {
        let y = line_data_y(outlier);
        let mut plot = LinePlot::new()
            .title(title)
            .x_label("x")
            .y_label("y")
            .y_range(0.0, 4.0);
        println!("{title}:");
        for (norm, label) in [
            (FitNorm::LInf, "E_inf"),
            (FitNorm::L1, "E_1"),
            (FitNorm::L2, "E_2"),
        ] {
            let fit = line_fit(&x, &y, norm, [1.0, 1.0], &NelderMeadOptions::default());
            let [a, b] = [fit.x[0], fit.x[1]];
            println!(
                "  {label}: y = {a:.4} x {b:+.4}  ({} iterations)",
                fit.iterations
            );
            let yf: Vec<f64> = xf.iter().map(|v| a * v + b).collect();
            let s = Series::line(&xf, &yf).label(label);
            plot = plot.series(if norm == FitNorm::L1 { s.dashed() } else { s });
        }
        plot = plot.series(Series::points(&x, &y).color(RED).width(5));
        fig = fig.panel(plot);
    }
    let path = figure_path("line_fits.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
