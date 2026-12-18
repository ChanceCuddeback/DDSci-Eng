//! Shared bits for the Chapter 1 binaries.

use dds::Mat;
use dds::core::image_io;
use dds_examples::data_path;

/// Load `data/dog.jpg` as grayscale, or fall back to a synthetic test image
/// (with a notice) so the examples run before you download the book data.
pub fn load_dog() -> anyhow::Result<Mat> {
    let path = data_path("dog.jpg");
    if path.exists() {
        println!("Loading {}", path.display());
        // Same RGB-to-gray conversion as the book's notebook, so results are comparable.
        Ok(image_io::load_grayscale_with(
            &path,
            image_io::GrayMethod::Mean,
        )?)
    } else {
        println!(
            "NOTE: {} not found (run `git submodule update --init`); using a synthetic image.",
            path.display()
        );
        Ok(synthetic_image(600, 800))
    }
}

/// Smooth blobs, stripes, concentric rings, a disk and a fine texture: a mix of
/// low-rank and high-rank structure, so truncation artifacts are visible.
pub fn synthetic_image(rows: usize, cols: usize) -> Mat {
    Mat::from_fn(rows, cols, |i, j| {
        let (y, x) = (i as f64 / rows as f64, j as f64 / cols as f64);
        let r2 = |cx: f64, cy: f64| (x - cx).powi(2) + (y - cy).powi(2);
        let mut v = 0.15 + 0.5 * (-r2(0.3, 0.4) / 0.02).exp() + 0.3 * (-r2(0.7, 0.6) / 0.05).exp();
        v += 0.1 * (40.0 * (x + 0.6 * y)).sin();
        // Concentric rings and a hard-edged disk are far from low rank.
        v += 0.12 * (90.0 * r2(0.25, 0.75).sqrt()).cos();
        if r2(0.75, 0.25) < 0.015 {
            v += 0.35;
        }
        // Deterministic pseudo-random texture.
        let h = ((i * 7919 + j * 104_729) % 1000) as f64 / 1000.0;
        v += 0.05 * (h - 0.5);
        v.clamp(0.0, 1.0)
    })
}
