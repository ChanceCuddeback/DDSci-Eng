//! Section 2.6: two-level Haar wavelet decomposition of an image (Fig. 2.27, left).
//!
//! The approximation (top left) is a half-, then quarter-resolution image; the
//! detail blocks hold edges at each scale. Each block is normalized by its own
//! maximum so the small details are visible, as in the notebook.
//!
//! Run: `cargo run -p ch02-fourier --bin wavelet_decomposition`

use ch02_fourier::{figure_path, load_dog};
use skeg_lab::core::linalg::{frobenius_norm, max_abs};
use skeg_lab::plot::{Figure, ImagePlot};
use skeg_lab::spectral::haar_wavedec2;

fn main() -> anyhow::Result<()> {
    let b = load_dog()?;
    let mut coeffs = haar_wavedec2(b.as_ref(), 2);
    let energy = |m: &skeg_lab::Mat| frobenius_norm(m.as_ref()).powi(2);
    let total: f64 = coeffs.matrices().map(energy).sum();
    println!(
        "energy fraction in the coarse approximation: {:.4} ({} of {} coefficients)",
        energy(&coeffs.approx) / total,
        coeffs.approx.nrows() * coeffs.approx.ncols(),
        coeffs.len()
    );
    for m in coeffs.matrices_mut() {
        *m = &*m / max_abs(m.as_ref());
    }
    let path = figure_path("wavelet_decomposition.png");
    Figure::new(1, 1)
        .panel_size(700, 900)
        .panel(
            ImagePlot::new(coeffs.to_array())
                .title("Two-level Haar decomposition")
                .range(-0.25, 0.75),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
