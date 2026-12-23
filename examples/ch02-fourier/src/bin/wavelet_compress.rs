//! Section 2.6: image compression with a four-level Haar wavelet transform
//! (Fig. 2.27, right), compared against FFT compression at the same budget.
//!
//! Run: `cargo run -p ch02-fourier --bin wavelet_compress`

use ch02_fourier::{figure_path, load_dog};
use skeg_lab::core::linalg::relative_error;
use skeg_lab::plot::{Figure, ImagePlot};
use skeg_lab::spectral::{fft2, fft2_compress_spectrum, haar_wavedec2};

fn main() -> anyhow::Result<()> {
    let b = load_dog()?;
    let coeffs = haar_wavedec2(b.as_ref(), 4);
    let spectrum = fft2(b.as_ref());

    println!("keep    Haar error   FFT error");
    let mut fig = Figure::new(2, 3)
        .panel_size(450, 600)
        .panel(ImagePlot::new(b.clone()).title("Original").range(0.0, 1.0));
    for keep in [0.1, 0.05, 0.01, 0.005] {
        let mut c = coeffs.clone();
        c.compress(keep);
        let rec = c.reconstruct();
        let e_haar = relative_error(b.as_ref(), rec.as_ref());
        let e_fft = relative_error(
            b.as_ref(),
            fft2_compress_spectrum(&spectrum, keep).image.as_ref(),
        );
        println!("{:>4.1}%   {e_haar:.4}       {e_fft:.4}", 100.0 * keep);
        fig = fig.panel(
            ImagePlot::new(rec)
                .title(format!(
                    "Haar, keep {}% (error {:.1}%)",
                    100.0 * keep,
                    100.0 * e_haar
                ))
                .range(0.0, 1.0),
        );
    }
    let path = figure_path("wavelet_compress.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
