//! Spectral differentiation on periodic grids (Section 2.2), and the finite-difference
//! baseline it is compared against.

use std::f64::consts::PI;
use std::fmt;
use std::sync::Arc;

use rustfft::{Fft, FftPlanner};
use skeg_lab_core::C64;

use crate::fft::fftfreq;

/// Angular wavenumbers `κ = 2π k / L` in FFT order, for a periodic domain of length `L`
/// (`2π · np.fft.fftfreq(n, L/n)`).
pub fn wavenumbers(n: usize, length: f64) -> Vec<f64> {
    fftfreq(n, length / n as f64)
        .into_iter()
        .map(|f| 2.0 * PI * f)
        .collect()
}

/// A periodic grid of `n` points on a domain of length `L`, with FFT plans and
/// wavenumbers computed once. Use it when differentiating many signals of the same
/// size, e.g. inside a PDE right-hand side.
#[derive(Clone)]
pub struct SpectralGrid {
    kappa: Vec<f64>,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

impl fmt::Debug for SpectralGrid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpectralGrid")
            .field("n", &self.kappa.len())
            .finish_non_exhaustive()
    }
}

impl SpectralGrid {
    /// Grid of `n` points on a periodic domain of length `length`.
    pub fn new(n: usize, length: f64) -> Self {
        let mut planner = FftPlanner::new();
        Self {
            kappa: wavenumbers(n, length),
            forward: planner.plan_fft_forward(n),
            inverse: planner.plan_fft_inverse(n),
        }
    }

    /// Number of grid points.
    pub fn len(&self) -> usize {
        self.kappa.len()
    }

    /// Whether the grid has no points.
    pub fn is_empty(&self) -> bool {
        self.kappa.is_empty()
    }

    /// Angular wavenumbers in FFT order.
    pub fn kappa(&self) -> &[f64] {
        &self.kappa
    }

    /// Forward DFT of a real signal on this grid.
    ///
    /// # Panics
    ///
    /// If `u.len()` differs from the grid size.
    pub fn fft(&self, u: &[f64]) -> Vec<C64> {
        assert_eq!(u.len(), self.len(), "signal length differs from grid");
        let mut buf: Vec<C64> = u.iter().map(|&v| C64::new(v, 0.0)).collect();
        self.forward.process(&mut buf);
        buf
    }

    /// Real part of the inverse DFT (normalized by `1/n`), consuming the spectrum.
    pub fn ifft_real(&self, mut uhat: Vec<C64>) -> Vec<f64> {
        self.inverse.process(&mut uhat);
        let n = uhat.len() as f64;
        uhat.iter().map(|c| c.re / n).collect()
    }

    /// Forward DFT of a complex signal on this grid, in place.
    ///
    /// # Panics
    ///
    /// If `u.len()` differs from the grid size.
    pub fn fft_complex_in_place(&self, u: &mut [C64]) {
        assert_eq!(u.len(), self.len(), "signal length differs from grid");
        self.forward.process(u);
    }

    /// Inverse DFT (normalized by `1/n`) of a complex spectrum on this grid, in place.
    ///
    /// # Panics
    ///
    /// If `uhat.len()` differs from the grid size.
    pub fn ifft_complex_in_place(&self, uhat: &mut [C64]) {
        assert_eq!(uhat.len(), self.len(), "spectrum length differs from grid");
        self.inverse.process(uhat);
        let n = uhat.len() as f64;
        for c in uhat {
            *c /= n;
        }
    }

    /// `order`-th derivative of a spectrum: multiply by `(iκ)^order` and invert.
    ///
    /// The result is the real part, as in the book's notebooks. For odd orders the
    /// Nyquist mode of a real signal contributes only to the imaginary part, so it
    /// drops out; for even orders it is kept.
    pub fn derivative_of_spectrum(&self, uhat: &[C64], order: u32) -> Vec<f64> {
        let ik = |k: f64| C64::new(0.0, k).powu(order);
        let d: Vec<C64> = uhat
            .iter()
            .zip(&self.kappa)
            .map(|(c, &k)| c * ik(k))
            .collect();
        self.ifft_real(d)
    }

    /// `order`-th derivative of a real periodic signal on this grid.
    pub fn derivative(&self, u: &[f64], order: u32) -> Vec<f64> {
        self.derivative_of_spectrum(&self.fft(u), order)
    }
}

/// First derivative of a periodic signal sampled on a domain of length `L`,
/// computed as `Re F⁻¹{ iκ F{f} }` (Eq. 2.44).
pub fn spectral_derivative(f: &[f64], length: f64) -> Vec<f64> {
    SpectralGrid::new(f.len(), length).derivative(f, 1)
}

/// Forward-difference derivative `(f[k+1] − f[k]) / dx`, with the last entry copied
/// from the one before it (the book's `dfFD` baseline, first-order accurate).
pub fn forward_difference(f: &[f64], dx: f64) -> Vec<f64> {
    let mut d: Vec<f64> = f.windows(2).map(|w| (w[1] - w[0]) / dx).collect();
    if let Some(&last) = d.last() {
        d.push(last);
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn sine_grid(n: usize, l: f64) -> Vec<f64> {
        (0..n).map(|i| l * i as f64 / n as f64).collect()
    }

    #[test]
    fn derivative_of_sine() {
        let (n, l) = (128, 2.0 * PI);
        let x = sine_grid(n, l);
        let f: Vec<f64> = x.iter().map(|t| (3.0 * t).sin()).collect();
        let df = spectral_derivative(&f, l);
        for (t, d) in x.iter().zip(&df) {
            assert_relative_eq!(*d, 3.0 * (3.0 * t).cos(), epsilon = 1e-10);
        }
    }

    #[test]
    fn second_derivative_of_cosine() {
        let (n, l) = (64, 4.0);
        let grid = SpectralGrid::new(n, l);
        let x = sine_grid(n, l);
        let w = 2.0 * PI * 3.0 / l;
        let f: Vec<f64> = x.iter().map(|t| (w * t).cos()).collect();
        let d2 = grid.derivative(&f, 2);
        for (t, d) in x.iter().zip(&d2) {
            assert_relative_eq!(*d, -w * w * (w * t).cos(), epsilon = 1e-9);
        }
    }

    #[test]
    fn forward_difference_keeps_length() {
        let d = forward_difference(&[0.0, 1.0, 4.0, 9.0], 1.0);
        assert_eq!(d, vec![1.0, 3.0, 5.0, 5.0]);
    }
}
