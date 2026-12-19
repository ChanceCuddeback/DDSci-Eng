//! Grayscale images to and from matrices.
//!
//! Pixel `(row, col)` maps to matrix entry `(row, col)`; intensities are scaled to `[0, 1]`.

use std::path::Path;

use image::{GrayImage, Luma};

use crate::{Mat, MatRef, Result};

/// How color pixels are reduced to one intensity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GrayMethod {
    /// Perceptual luma (Rec. 601 weights), like most image tools.
    #[default]
    Luma,
    /// Plain average of R, G, B: what the book's code does (`np.mean(A, -1)`).
    Mean,
}

/// Load any image supported by the `image` crate as a grayscale matrix in `[0, 1]`
/// using [`GrayMethod::Luma`].
pub fn load_grayscale(path: impl AsRef<Path>) -> Result<Mat> {
    load_grayscale_with(path, GrayMethod::Luma)
}

/// Load an image as a grayscale matrix in `[0, 1]` with the given conversion.
pub fn load_grayscale_with(path: impl AsRef<Path>, method: GrayMethod) -> Result<Mat> {
    let img = image::open(path)?;
    Ok(match method {
        GrayMethod::Luma => gray_to_mat(&img.into_luma8()),
        GrayMethod::Mean => {
            let rgb = img.into_rgb8();
            let (w, h) = rgb.dimensions();
            Mat::from_fn(h as usize, w as usize, |i, j| {
                let p = rgb.get_pixel(j as u32, i as u32).0;
                // Mean first, then scale: bit-identical to `np.mean(A, -1) / 255`.
                p.iter().copied().map(f64::from).sum::<f64>() / 3.0 / 255.0
            })
        }
    })
}

/// Convert an 8-bit grayscale image to a matrix in `[0, 1]`.
pub fn gray_to_mat(img: &GrayImage) -> Mat {
    let (w, h) = img.dimensions();
    Mat::from_fn(h as usize, w as usize, |i, j| {
        f64::from(img.get_pixel(j as u32, i as u32)[0]) / 255.0
    })
}

/// Convert a matrix to an 8-bit grayscale image, clamping values to `[0, 1]`.
pub fn mat_to_gray(m: MatRef<'_>) -> GrayImage {
    GrayImage::from_fn(m.ncols() as u32, m.nrows() as u32, |x, y| {
        let v = m[(y as usize, x as usize)].clamp(0.0, 1.0);
        Luma([(v * 255.0).round() as u8])
    })
}

/// Save a matrix as a grayscale image (format from the file extension), clamping to `[0, 1]`.
pub fn save_grayscale(m: MatRef<'_>, path: impl AsRef<Path>) -> Result<()> {
    mat_to_gray(m).save(path)?;
    Ok(())
}

/// Average a factor-`k` block of pixels into one, shrinking the image (cheap anti-aliased resize).
///
/// # Panics
///
/// If `k` is zero.
pub fn downsample(m: MatRef<'_>, k: usize) -> Mat {
    assert!(k >= 1, "downsample factor must be at least 1");
    let (r, c) = (m.nrows() / k, m.ncols() / k);
    Mat::from_fn(r, c, |i, j| {
        let mut s = 0.0;
        for di in 0..k {
            for dj in 0..k {
                s += m[(i * k + di, j * k + dj)];
            }
        }
        s / (k * k) as f64
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let m = Mat::from_fn(3, 4, |i, j| (i * 4 + j) as f64 / 11.0);
        let back = gray_to_mat(&mat_to_gray(m.as_ref()));
        for i in 0..3 {
            for j in 0..4 {
                assert!((m[(i, j)] - back[(i, j)]).abs() < 1.0 / 255.0);
            }
        }
    }
}
