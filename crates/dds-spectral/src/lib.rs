//! Fourier analysis (Brunton & Kutz, Ch. 2).
//!
//! Thin, NumPy-flavoured wrappers over [`rustfft`]: unnormalized forward transform,
//! `1/n`-normalized inverse, as in MATLAB and `NumPy`.
//!
//! Planned: windowed FFT / spectrogram, wavelets, 2-D FFT.

use std::f64::consts::PI;

pub use num_complex::Complex64;
use rustfft::FftPlanner;

/// Forward DFT of a real signal.
pub fn fft(x: &[f64]) -> Vec<Complex64> {
    let mut buf: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    fft_in_place(&mut buf);
    buf
}

/// Forward DFT in place.
pub fn fft_in_place(buf: &mut [Complex64]) {
    FftPlanner::new().plan_fft_forward(buf.len()).process(buf);
}

/// Inverse DFT, normalized by `1/n` so `ifft(fft(x)) == x`.
pub fn ifft(x: &[Complex64]) -> Vec<Complex64> {
    let mut buf = x.to_vec();
    FftPlanner::new()
        .plan_fft_inverse(buf.len())
        .process(&mut buf);
    let n = buf.len() as f64;
    for c in &mut buf {
        *c /= n;
    }
    buf
}

/// Power spectral density `|X_k|² / n`, as used in the book's denoising example.
pub fn psd(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    fft(x).iter().map(|c| c.norm_sqr() / n).collect()
}

/// Sample frequencies (cycles per unit time) for an `n`-point DFT with spacing `dt`,
/// in FFT order: `[0, 1, ..., n/2-1, -n/2, ..., -1] / (n dt)` (like `np.fft.fftfreq`).
pub fn fftfreq(n: usize, dt: f64) -> Vec<f64> {
    let half = n.div_ceil(2);
    (0..n)
        .map(|k| {
            if k < half {
                k as f64
            } else {
                k as f64 - n as f64
            }
        })
        .map(|k| k / (n as f64 * dt))
        .collect()
}

/// Angular wavenumbers `κ = 2π k / L` in FFT order, for a periodic domain of length `L`.
pub fn wavenumbers(n: usize, length: f64) -> Vec<f64> {
    fftfreq(n, length / n as f64)
        .into_iter()
        .map(|f| 2.0 * PI * f)
        .collect()
}

/// Derivative of a periodic signal sampled on `[0, L)` via `F⁻¹{ iκ F{f} }`.
pub fn spectral_derivative(f: &[f64], length: f64) -> Vec<f64> {
    let kappa = wavenumbers(f.len(), length);
    let mut fhat = fft(f);
    for (c, &k) in fhat.iter_mut().zip(&kappa) {
        *c *= Complex64::new(0.0, k);
    }
    // Zero the Nyquist mode for even n: its derivative is ill-defined for real signals.
    if f.len() % 2 == 0 {
        fhat[f.len() / 2] = Complex64::new(0.0, 0.0);
    }
    ifft(&fhat).iter().map(|c| c.re).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn round_trip() {
        let x: Vec<f64> = (0..37)
            .map(|i| (f64::from(i) * 0.3).sin() + 0.1 * f64::from(i))
            .collect();
        let back = ifft(&fft(&x));
        for (a, b) in x.iter().zip(&back) {
            assert_relative_eq!(*a, b.re, epsilon = 1e-12);
        }
    }

    #[test]
    fn fftfreq_matches_numpy() {
        assert_eq!(fftfreq(4, 0.5), vec![0.0, 0.5, -1.0, -0.5]);
        assert_eq!(fftfreq(5, 1.0), vec![0.0, 0.2, 0.4, -0.4, -0.2]);
    }

    #[test]
    fn derivative_of_sine() {
        let n = 128;
        let l = 2.0 * PI;
        let x: Vec<f64> = (0..n).map(|i| l * f64::from(i) / f64::from(n)).collect();
        let f: Vec<f64> = x.iter().map(|t| (3.0 * t).sin()).collect();
        let df = spectral_derivative(&f, l);
        for (t, d) in x.iter().zip(&df) {
            assert_relative_eq!(*d, 3.0 * (3.0 * t).cos(), epsilon = 1e-10);
        }
    }
}
