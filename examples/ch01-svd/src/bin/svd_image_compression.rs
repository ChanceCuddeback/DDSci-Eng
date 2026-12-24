//! Section 1.2: image compression by truncated SVD.
//!
//! Reconstructs the image at ranks 5, 20 and 100 and plots the singular value
//! spectrum with its cumulative energy, as in the book's dog-image figures.
//!
//! Run: `cargo run -p ch01-svd --bin svd_image_compression`

use skeg_lab::core::linalg::relative_error;
use skeg_lab::decomp::Svd;
use skeg_lab::plot::{Figure, ImagePlot, LinePlot, Series};
use skeg_lab_examples::{output_path, timed};

const RANKS: [usize; 3] = [5, 20, 100];

fn main() -> anyhow::Result<()> {
    let x = ch01_svd::load_dog()?;
    let (n, m) = (x.nrows(), x.ncols());
    println!("Image: {n} x {m}");

    let svd = timed("Thin SVD", || Svd::new(x.as_ref()))?;

    // Reconstructions.
    // Panels shaped like the image (the dog is portrait), about 560 px on the long side.
    let (pw, ph) = if n > m {
        (560 * m / n, 560)
    } else {
        (560, 560 * n / m)
    };
    let mut fig = Figure::new(2, 2).panel_size(pw as u32, ph as u32 + 40);
    fig = fig.panel(ImagePlot::new(x.clone()).title("Original").range(0.0, 1.0));
    for r in RANKS {
        let xr = svd.reconstruct(r);
        let storage = r as f64 * (n + m + 1) as f64 / (n * m) as f64;
        println!(
            "r = {r:>3}: relative error {:.4}, storage {:.2}% of original",
            relative_error(x.as_ref(), xr.as_ref()),
            100.0 * storage
        );
        let title = format!("r = {r}, {:.2}% storage", 100.0 * storage);
        fig = fig.panel(ImagePlot::new(xr).title(title).range(0.0, 1.0));
    }
    let path = output_path("ch01", "svd_image_compression.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());

    // Singular values and cumulative energy, with the chosen ranks marked.
    let k: Vec<f64> = (1..=svd.len()).map(|i| i as f64).collect();
    let energy = svd.cumulative_energy();
    let mark_x: Vec<f64> = RANKS.iter().map(|&r| r as f64).collect();
    let mark_s: Vec<f64> = RANKS.iter().map(|&r| svd.s[r - 1]).collect();
    let mark_e: Vec<f64> = RANKS.iter().map(|&r| energy[r - 1]).collect();

    let path = output_path("ch01", "svd_singular_values.png");
    Figure::new(1, 2)
        .panel(
            LinePlot::new()
                .title("Singular values")
                .x_label("k")
                .y_label("σ_k")
                .log_y(true)
                .series(Series::line(&k, &svd.s))
                .series(Series::points(&mark_x, &mark_s).label("r = 5, 20, 100")),
        )
        .panel(
            LinePlot::new()
                .title("Cumulative energy")
                .x_label("k")
                .y_label("Σσ / total")
                .y_range(0.0, 1.0)
                .series(Series::line(&k, &energy))
                .series(Series::points(&mark_x, &mark_e).label("r = 5, 20, 100")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
