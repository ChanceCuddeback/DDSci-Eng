//! Section 3.1: natural images are sparse in the Fourier basis (Fig. 3.3).
//!
//! Keeping only the largest 5% of the jellyfish image's 2-D Fourier coefficients
//! reproduces it almost perfectly: this compressibility is what compressed sensing
//! exploits.
//!
//! Run: `cargo run -p ch03-sparsity --bin jelly_compress`

use ch03_sparsity::{data_path, figure_path};
use skeg_lab::core::image_io::{GrayMethod, load_grayscale_with};
use skeg_lab::core::linalg::relative_error;
use skeg_lab::plot::{Figure, ImagePlot};
use skeg_lab::spectral::{CMat, Complex64, fft2, fft2_compress_spectrum, fftshift2, log_magnitude};

fn main() -> anyhow::Result<()> {
    let img = load_grayscale_with(data_path("jelly.jpg"), GrayMethod::Mean)?;
    let spectrum = fft2(img.as_ref());
    let keep = 0.05;
    let c = fft2_compress_spectrum(&spectrum, keep);
    let truncated = CMat::from_fn(spectrum.nrows(), spectrum.ncols(), |i, j| {
        let z = spectrum[(i, j)];
        if z.norm() > c.threshold {
            z
        } else {
            Complex64::new(0.0, 0.0)
        }
    });
    let err = relative_error(img.as_ref(), c.image.as_ref());
    println!(
        "{} × {} image: kept {} of {} coefficients ({:.0}%), relative error {err:.4}",
        img.nrows(),
        img.ncols(),
        c.kept,
        img.nrows() * img.ncols(),
        100.0 * keep
    );

    let fig = Figure::new(2, 2)
        .panel_size(450, 600)
        .panel(ImagePlot::new(img).title("Original").range(0.0, 1.0))
        .panel(ImagePlot::new(log_magnitude(&fftshift2(&spectrum), 1.0)).title("log |FFT|"))
        .panel(ImagePlot::new(log_magnitude(&fftshift2(&truncated), 1.0)).title("Largest 5%"))
        .panel(
            ImagePlot::new(c.image)
                .title(format!("Reconstruction (error {:.1}%)", 100.0 * err))
                .range(0.0, 1.0),
        );
    let path = figure_path("jelly_compress.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
