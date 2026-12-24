//! Section 2.1: Fourier series of a hat function (Figs. 2.3–2.4).
//!
//! Partial sums converge to the hat function; its coefficients decay like `1/k²`
//! because the function is continuous with a discontinuous derivative.
//!
//! Run: `cargo run -p ch02-fourier --bin fourier_series`

use ch02_fourier::{figure_path, hat_function};
use skeg_lab::core::stats::median;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::spectral::FourierSeries;

fn main() -> anyhow::Result<()> {
    let hat = hat_function();
    let kmax = 99;
    let fs = FourierSeries::from_samples(&hat.x, &hat.f, hat.period, kmax);

    let mut sums = LinePlot::new()
        .title("Hat function and partial sums")
        .x_label("x")
        .series(
            Series::line(&hat.x, &hat.f)
                .label("f")
                .color(skeg_lab::plot::plotters::style::BLACK)
                .width(3),
        );
    for k in [1, 3, 5, 7, 19] {
        sums = sums.series(
            Series::line(&hat.x, &fs.partial_sum(&hat.x, k))
                .label(format!("K = {k}"))
                .width(1),
        );
    }

    // |a_k| on a log scale; odd-even zeros of the hat's spectrum are left out.
    let errs = fs.truncation_errors(&hat.x, &hat.f);
    let (k_nz, a_nz): (Vec<f64>, Vec<f64>) =
        fs.a.iter()
            .enumerate()
            .map(|(k, &a)| (k as f64, if k == 0 { a / 2.0 } else { a }.abs()))
            .filter(|&(_, a)| a > 1e-14)
            .unzip();
    // The notebook's marker: last order whose error exceeds a noise-floor estimate.
    let thresh = median(errs.iter().copied()) * (errs.len() as f64).sqrt() * 4.0 / 3f64.sqrt();
    let r = errs.iter().rposition(|&e| e > thresh).unwrap_or(0);
    println!(
        "a_1 = {:.6}, a_3 = {:.6} (ratio {:.2}, 1/k² predicts 9)",
        fs.a[1],
        fs.a[3],
        fs.a[1] / fs.a[3]
    );
    println!(
        "relative error: K=1 {:.3e}, K=10 {:.3e}, K=99 {:.3e}; marker at K = {r}",
        errs[1], errs[10], errs[kmax]
    );

    let k: Vec<f64> = (0..=kmax).map(|k| k as f64).collect();
    let path = figure_path("fourier_series.png");
    Figure::new(3, 1)
        .panel_size(900, 380)
        .panel(sums)
        .panel(
            LinePlot::new()
                .title("Fourier coefficients |a_k|")
                .x_label("k")
                .log_y(true)
                .series(Series::line(&k_nz, &a_nz))
                .series(
                    Series::points(&[r as f64], &[fs.a[r].abs().max(1e-14)])
                        .label(format!("K = {r}")),
                ),
        )
        .panel(
            LinePlot::new()
                .title("Relative L² error of the K-term partial sum")
                .x_label("K")
                .log_y(true)
                .series(Series::line(&k, &errs))
                .series(Series::points(&[r as f64], &[errs[r]]).label(format!("K = {r}"))),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
