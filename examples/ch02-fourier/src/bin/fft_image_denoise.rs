//! Section 2.6: image denoising with a low-pass Fourier filter (Fig. 2.26).
//!
//! The noise spreads evenly over all frequencies, while the image's energy sits at
//! low frequencies; zeroing everything outside a disk of radius 150 removes most of
//! the noise.
//!
//! The noise mimics the notebook's `200 · randn` cast to `uint8` (which wraps, so it
//! is nearly uniform over 0–255).
//!
//! Run: `cargo run -p ch02-fourier --bin fft_image_denoise`

use ch02_fourier::{book_image_noise, figure_path, load_dog, rng};
use skeg_lab::Mat;
use skeg_lab::core::linalg::{entries, min_max, relative_error};
use skeg_lab::core::stats::mean;
use skeg_lab::plot::{Figure, ImagePlot};
use skeg_lab::spectral::filter::lowpass_disk_spectrum;
use skeg_lab::spectral::{fft2, fftshift2, ifft2_real, log_magnitude};

fn main() -> anyhow::Result<()> {
    let b = load_dog()?;
    let noise = book_image_noise(b.nrows(), b.ncols(), &mut rng(0));
    let noisy = Mat::from_fn(b.nrows(), b.ncols(), |i, j| b[(i, j)] + noise[(i, j)]);

    let mut spectrum = fft2(noisy.as_ref());
    let before = log_magnitude(&fftshift2(&spectrum), 1.0 / 255.0);
    lowpass_disk_spectrum(&mut spectrum, 150.0);
    let after = log_magnitude(&fftshift2(&spectrum), 1.0 / 255.0);
    let filtered = ifft2_real(&spectrum);

    // The noise has a nonzero mean (≈ 0.5); compare after removing each image's mean.
    let centered = |m: &Mat| {
        let mean = mean(entries(m.as_ref()));
        Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)] - mean)
    };
    let (bc, nc, fc) = (centered(&b), centered(&noisy), centered(&filtered));
    println!(
        "relative error after removing the mean: noisy {:.3}, filtered {:.3}",
        relative_error(bc.as_ref(), nc.as_ref()),
        relative_error(bc.as_ref(), fc.as_ref())
    );

    let (lo, hi) = min_max(before.as_ref()).unwrap_or((0.0, 1.0));
    let path = figure_path("fft_image_denoise.png");
    Figure::new(2, 2)
        .panel_size(450, 600)
        .panel(ImagePlot::new(noisy).title("Noisy image"))
        .panel(
            ImagePlot::new(before)
                .title("log |FFT| of noisy image")
                .range(lo, hi),
        )
        .panel(ImagePlot::new(filtered).title("Filtered image"))
        .panel(
            ImagePlot::new(after)
                .title("Disk of radius 150 kept")
                .range(lo, hi),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
