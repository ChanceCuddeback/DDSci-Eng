//! Section 2.6: image compression by truncating the 2-D FFT (Fig. 2.25).
//!
//! Keeping only the largest few percent of Fourier coefficients leaves the image
//! nearly unchanged: natural images are sparse in the Fourier basis.
//!
//! Run: `cargo run -p ch02-fourier --bin fft_compress`

use ch02_fourier::{figure_path, load_dog};
use skeg_lab::core::linalg::relative_error;
use skeg_lab::plot::{Figure, ImagePlot};
use skeg_lab::spectral::{fft2, fft2_compress_spectrum};

fn main() -> anyhow::Result<()> {
    let b = load_dog()?;
    let spectrum = fft2(b.as_ref());
    let total = b.nrows() * b.ncols();

    let mut fig = Figure::new(2, 3)
        .panel_size(450, 600)
        .panel(ImagePlot::new(b.clone()).title("Original").range(0.0, 1.0));
    for keep in [0.1, 0.05, 0.01, 0.002] {
        let c = fft2_compress_spectrum(&spectrum, keep);
        let err = relative_error(b.as_ref(), c.image.as_ref());
        println!(
            "keep {:>5.1}%: {:>7} of {total} coefficients, relative error {err:.4}",
            100.0 * keep,
            c.kept
        );
        fig = fig.panel(
            ImagePlot::new(c.image)
                .title(format!(
                    "Keep {}% (error {:.1}%)",
                    100.0 * keep,
                    100.0 * err
                ))
                .range(0.0, 1.0),
        );
    }
    let path = figure_path("fft_compress.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
