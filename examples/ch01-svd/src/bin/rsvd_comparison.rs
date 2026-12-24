//! Section 1.8: randomized SVD versus the exact SVD.
//!
//! Compares the leading singular values for 0, 1 and 2 power iterations, and
//! shows the rank-r reconstructions side by side.
//!
//! Run: `cargo run -p ch01-svd --bin rsvd_comparison`

use skeg_lab::core::linalg::relative_error;
use skeg_lab::decomp::{RsvdOptions, Svd, randomized_svd};
use skeg_lab::plot::{Figure, ImagePlot, LinePlot, Series};
use skeg_lab_examples::{output_path, timed};

const R: usize = 50;

fn main() -> anyhow::Result<()> {
    let x = ch01_svd::load_dog()?;
    let exact = timed("Exact SVD", || Svd::new(x.as_ref()))?;

    let k: Vec<f64> = (1..=R).map(|i| i as f64).collect();
    let mut spectrum = LinePlot::new()
        .title(format!("Leading {R} singular values"))
        .x_label("k")
        .y_label("σ_k")
        .log_y(true)
        .series(Series::line(&k, &exact.s[..R]).label("exact").width(3));

    let mut best = None;
    for q in 0..=2 {
        let opts = RsvdOptions {
            power_iters: q,
            ..Default::default()
        };
        let label = format!("rSVD, q = {q}");
        let approx = timed(&label, || randomized_svd(x.as_ref(), R, opts))?;
        let err = relative_error(x.as_ref(), approx.reconstruct(R).as_ref());
        println!("  rank-{R} relative error {err:.4}");
        spectrum = spectrum.series(Series::line(&k, &approx.s).label(label));
        best = Some(approx);
    }
    println!(
        "  (optimal rank-{R} error from exact SVD: {:.4})",
        relative_error(x.as_ref(), exact.reconstruct(R).as_ref())
    );

    let path = output_path("ch01", "rsvd_comparison.png");
    Figure::new(1, 3)
        .panel_size(560, 460)
        .panel(
            ImagePlot::new(exact.reconstruct(R))
                .title(format!("Exact SVD, r = {R}"))
                .range(0.0, 1.0),
        )
        .panel(
            ImagePlot::new(best.expect("ran").reconstruct(R))
                .title(format!("rSVD (q = 2), r = {R}"))
                .range(0.0, 1.0),
        )
        .panel(spectrum)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
