//! Section 2.2: the DFT matrix (Fig. 2.8), and how much faster the FFT is.
//!
//! Run: `cargo run -p ch02-fourier --bin dft_matrix`

use ch02_fourier::figure_path;
use skeg_lab::Mat;
use skeg_lab::core::C64;
use skeg_lab::plot::{Colormap, Figure, ImagePlot};
use skeg_lab::spectral::{dft_matrix, fft};
use skeg_lab_examples::timed;

fn main() -> anyhow::Result<()> {
    let n = 256;
    let f = dft_matrix(n);
    let re = Mat::from_fn(n, n, |j, k| f[(j, k)].re);
    let im = Mat::from_fn(n, n, |j, k| f[(j, k)].im);

    // F x equals fft(x); the FFT is O(n log n) instead of O(n²). Timed at a larger n,
    // where the difference is measurable.
    let m = 4096;
    let big = dft_matrix(m);
    let x: Vec<f64> = (0..m)
        .map(|i| (0.05 * i as f64).sin() + 0.3 * (0.4 * i as f64).cos())
        .collect();
    let fx = timed("matrix-vector DFT (n = 4096)", || {
        (0..m)
            .map(|j| (0..m).map(|k| big[(j, k)] * x[k]).sum::<C64>())
            .collect::<Vec<_>>()
    });
    let ffx = timed("FFT              (n = 4096)", || fft(&x));
    let err = fx
        .iter()
        .zip(&ffx)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max);
    println!("max |F x - fft(x)| = {err:.2e}");

    let path = figure_path("dft_matrix.png");
    Figure::new(1, 2)
        .panel_size(560, 580)
        .panel(
            ImagePlot::new(re)
                .title("Re F (n = 256)")
                .colormap(Colormap::RdBu)
                .range(-1.0, 1.0),
        )
        .panel(
            ImagePlot::new(im)
                .title("Im F")
                .colormap(Colormap::RdBu)
                .range(-1.0, 1.0),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
