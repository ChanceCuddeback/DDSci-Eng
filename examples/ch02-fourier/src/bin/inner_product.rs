//! Section 2.1: the inner product of two functions as the limit of a sum (Fig. 2.1).
//!
//! Two functions known only at 27 samples are interpolated with cubic splines. The
//! discrete inner product `Σ f(x_k) g(x_k) Δx` approaches the integral `∫ f g dx`
//! as the sampling is refined.
//!
//! Run: `cargo run -p ch02-fourier --bin inner_product`

use ch02_fourier::{figure_path, inner_product_fine_grid, inner_product_samples};
use skeg_lab::core::interp::{CubicSpline, SplineBoundary};
use skeg_lab::plot::plotters::style::BLACK;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};

fn main() -> anyhow::Result<()> {
    let (x, f, g) = inner_product_samples();
    let fs = CubicSpline::new(&x, &f, SplineBoundary::NotAKnot)?;
    let gs = CubicSpline::new(&x, &g, SplineBoundary::NotAKnot)?;
    let xf = inner_product_fine_grid(&x);
    let (ff, gf) = (fs.eval_many(&xf), gs.eval_many(&xf));

    // Riemann sums of f·g on [x_1, x_25] with ever finer spacing, using the splines
    // between samples; the coarsest uses only the original data.
    let (a, b) = (x[1], x[x.len() - 3]);
    println!("<f, g> on [{a:.1}, {b:.1}] as Σ f g Δx:");
    for steps in [24, 48, 96, 960, 9600] {
        let dx = (b - a) / f64::from(steps);
        let sum: f64 = (0..steps)
            .map(|k| a + f64::from(k) * dx)
            .map(|t| fs.eval(t) * gs.eval(t))
            .sum::<f64>()
            * dx;
        println!("  Δx = {dx:.5}: {sum:.6}");
    }

    // The notebook trims 10 fine points at each end and 1–2 samples, avoiding the
    // zero padding at the edges.
    let trim = 10..xf.len() - 10;
    let path = figure_path("inner_product.png");
    Figure::new(1, 1)
        .panel_size(900, 500)
        .panel(
            LinePlot::new()
                .title("Samples of f and g, interpolated by cubic splines")
                .x_label("x")
                .series(
                    Series::line(&xf[trim.clone()], &ff[trim.clone()])
                        .label("f (spline)")
                        .color(BLACK),
                )
                .series(
                    Series::points(&x[1..x.len() - 2], &f[1..f.len() - 2])
                        .label("f (samples)")
                        .color(PALETTE[0]),
                )
                .series(
                    Series::line(&xf[trim.clone()], &gf[trim])
                        .label("g (spline)")
                        .color(BLACK)
                        .dashed(),
                )
                .series(
                    Series::points(&x[1..x.len() - 2], &g[1..g.len() - 2])
                        .label("g (samples)")
                        .color(PALETTE[1]),
                ),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
