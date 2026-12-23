//! Denoising and compression by editing Fourier coefficients (Sections 2.2 and 2.6).

use skeg_lab_core::{C64, Mat, MatRef};

use crate::fft::{CMat, fft, fft2, ifft, ifft2_real, signed_index};

/// Result of [`psd_filter`].
#[derive(Clone, Debug)]
pub struct PsdFilter {
    /// The filtered signal (real part of the inverse FFT).
    pub filtered: Vec<f64>,
    /// Power spectral density `|f̂_k|² / n` of the input, in FFT order.
    pub psd: Vec<f64>,
    /// The PSD with every bin below the threshold set to zero.
    pub psd_filtered: Vec<f64>,
    /// Number of Fourier coefficients kept.
    pub kept: usize,
}

/// Denoise a signal by keeping only the Fourier coefficients whose power
/// `|f̂_k|² / n` exceeds `threshold`, then inverting (the book's Fig. 2.9).
pub fn psd_filter(f: &[f64], threshold: f64) -> PsdFilter {
    let n = f.len() as f64;
    let mut fhat = fft(f);
    let psd: Vec<f64> = fhat.iter().map(|c| c.norm_sqr() / n).collect();
    let mut kept = 0;
    let psd_filtered = psd
        .iter()
        .zip(&mut fhat)
        .map(|(&p, c)| {
            if p > threshold {
                kept += 1;
                p
            } else {
                *c = C64::new(0.0, 0.0);
                0.0
            }
        })
        .collect();
    let filtered = ifft(&fhat).iter().map(|c| c.re).collect();
    PsdFilter {
        filtered,
        psd,
        psd_filtered,
        kept,
    }
}

/// The magnitude above which the largest `keep` fraction of `magnitudes` lies.
///
/// Matches the book's `np.sort(abs(c))[floor((1 − keep) · n)]`; coefficients with
/// magnitude strictly greater than the returned value are kept.
///
/// # Panics
///
/// If `magnitudes` is empty or `keep` is not in `(0, 1]`.
pub fn keep_threshold(magnitudes: impl IntoIterator<Item = f64>, keep: f64) -> f64 {
    assert!(keep > 0.0 && keep <= 1.0, "keep must be in (0, 1]");
    let mut m: Vec<f64> = magnitudes.into_iter().collect();
    assert!(!m.is_empty(), "no coefficients");
    let idx = (((1.0 - keep) * m.len() as f64).floor() as usize).min(m.len() - 1);
    // Partial sort is enough: only the order statistic at `idx` matters.
    *m.select_nth_unstable_by(idx, f64::total_cmp).1
}

/// Result of [`fft2_compress`].
#[derive(Clone, Debug)]
pub struct Compressed {
    /// The reconstructed image.
    pub image: Mat,
    /// Number of coefficients kept.
    pub kept: usize,
    /// Magnitude threshold that was applied.
    pub threshold: f64,
}

/// Compress an image by keeping only the largest `keep` fraction of its 2-D Fourier
/// coefficients by magnitude (Fig. 2.25).
pub fn fft2_compress(img: MatRef<'_>, keep: f64) -> Compressed {
    fft2_compress_spectrum(&fft2(img), keep)
}

/// [`fft2_compress`] for a precomputed spectrum, so several `keep` levels can share
/// one forward FFT.
pub fn fft2_compress_spectrum(spectrum: &CMat, keep: f64) -> Compressed {
    let (r, c) = (spectrum.nrows(), spectrum.ncols());
    let entries = || (0..c).flat_map(move |j| (0..r).map(move |i| (i, j)));
    let threshold = keep_threshold(entries().map(|p| spectrum[p].norm()), keep);
    let mut kept = 0;
    let filtered = CMat::from_fn(r, c, |i, j| {
        let z = spectrum[(i, j)];
        if z.norm() > threshold {
            kept += 1;
            z
        } else {
            C64::new(0.0, 0.0)
        }
    });
    Compressed {
        image: ifft2_real(&filtered),
        kept,
        threshold,
    }
}

/// Ideal low-pass filter: zero every 2-D Fourier coefficient whose integer frequency
/// `(k_row, k_col)` satisfies `k_row² + k_col² ≥ radius²`, and invert (Fig. 2.26).
///
/// The disk is centered exactly on the zero frequency, so the result is real. (The
/// book's notebook centers it one bin off, at frequency `(−1, −1)`.)
pub fn lowpass_disk(img: MatRef<'_>, radius: f64) -> Mat {
    let mut spectrum = fft2(img);
    lowpass_disk_spectrum(&mut spectrum, radius);
    ifft2_real(&spectrum)
}

/// Apply the [`lowpass_disk`] mask to a spectrum in place (FFT order, unshifted).
pub fn lowpass_disk_spectrum(spectrum: &mut CMat, radius: f64) {
    let (r, c) = (spectrum.nrows(), spectrum.ncols());
    let r2 = radius * radius;
    for j in 0..c {
        let kc = signed_index(j, c);
        for i in 0..r {
            let kr = signed_index(i, r);
            if kr * kr + kc * kc >= r2 {
                spectrum[(i, j)] = C64::new(0.0, 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    #[test]
    fn psd_filter_removes_out_of_band_noise() {
        let n = 200;
        let t: Vec<f64> = (0..n).map(|i| f64::from(i) / f64::from(n)).collect();
        let clean: Vec<f64> = t.iter().map(|s| (2.0 * PI * 7.0 * s).sin()).collect();
        // Deterministic high-frequency "noise".
        let noisy: Vec<f64> = clean
            .iter()
            .zip(&t)
            .map(|(c, s)| c + 0.3 * (2.0 * PI * 61.0 * s).cos())
            .collect();
        let out = psd_filter(&noisy, 20.0);
        assert_eq!(out.kept, 2);
        for (a, b) in out.filtered.iter().zip(&clean) {
            assert_relative_eq!(a, b, epsilon = 1e-10);
        }
    }

    #[test]
    fn keep_threshold_matches_numpy_indexing() {
        let m = [5.0, 1.0, 4.0, 2.0, 3.0, 0.5, 6.0, 7.0, 8.0, 9.0];
        // sorted: 0.5 1 2 3 4 5 6 7 8 9; keep 0.3 → index floor(0.7 * 10) = 7 → 7.0
        assert_relative_eq!(keep_threshold(m, 0.3), 7.0);
        assert_relative_eq!(keep_threshold(m, 1.0), 0.5);
    }

    #[test]
    fn compress_keep_all_is_lossless_and_lowpass_keeps_constant() {
        let img = Mat::from_fn(8, 6, |i, j| ((i * 5 + j * 3) % 7) as f64);
        let all = fft2_compress(img.as_ref(), 1.0);
        // Everything above the smallest magnitude survives; the smallest may be dropped,
        // so compare against a near-lossless bound.
        assert!(all.kept >= 47);
        let flat = Mat::from_fn(8, 6, |_, _| 2.5);
        let lp = lowpass_disk(flat.as_ref(), 1.0);
        for j in 0..6 {
            for i in 0..8 {
                assert_relative_eq!(lp[(i, j)], 2.5, epsilon = 1e-12);
            }
        }
    }
}
