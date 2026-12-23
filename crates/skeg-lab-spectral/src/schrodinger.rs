//! Linear and nonlinear Schrödinger equations on a periodic domain (Sections 11.2–11.3).
//!
//! [`Schrodinger`] solves
//!
//! ```text
//! i u_t + ½ u_xx − V(x) u + κ |u|² u = 0
//! ```
//!
//! which covers both of the book's Chapter 11 examples: the quantum harmonic
//! oscillator (Eq. 11.23, `V = x²/2`, `κ = 0`) and the nonlinear Schrödinger equation
//! (Eq. 11.29, `V = 0`, `κ = 1`). As in Codes 11.1–11.4 the state is advanced in Fourier
//! space, `û_t = −(i/2) κ_k² û − i F{V u} + iκ F{|u|² u}`.
//!
//! The book integrates with `ode45` (the notebooks with `odeint`). Here the stiff
//! dispersive term is handled exactly with an integrating factor and the rest with
//! classical RK4 (Lawson's method). The step is limited only by the potential and the
//! nonlinearity, not by `κ_max²`; the error is `O(Δt⁴)` (about 4e-9 relative for the
//! book's `N = 2` soliton at `Δt = 5e-4`).

use skeg_lab_core::C64;

use crate::derivative::SpectralGrid;
use crate::fft::CMat;

/// `i u_t + ½ u_xx − V(x) u + κ |u|² u = 0` on a periodic grid.
#[derive(Clone, Debug)]
pub struct Schrodinger {
    grid: SpectralGrid,
    potential: Vec<f64>,
    nonlinearity: f64,
}

impl Schrodinger {
    /// Free (linear, `V = 0`) Schrödinger equation on `n` points over length `length`.
    pub fn free(n: usize, length: f64) -> Self {
        Self {
            grid: SpectralGrid::new(n, length),
            potential: vec![0.0; n],
            nonlinearity: 0.0,
        }
    }

    /// The nonlinear Schrödinger equation `i u_t + ½ u_xx + |u|² u = 0` (Eq. 11.29).
    pub fn nls(n: usize, length: f64) -> Self {
        Self::free(n, length).with_nonlinearity(1.0)
    }

    /// The quantum harmonic oscillator `i u_t + ½ u_xx − (x²/2) u = 0` (Eq. 11.23)
    /// sampled at the grid points `x` of a periodic domain of length `length`.
    pub fn harmonic(x: &[f64], length: f64) -> Self {
        Self::free(x.len(), length).with_potential(x.iter().map(|v| 0.5 * v * v).collect())
    }

    /// Replace the potential `V(x)`, one value per grid point.
    ///
    /// # Panics
    ///
    /// If `potential.len()` differs from the grid size.
    #[must_use]
    pub fn with_potential(mut self, potential: Vec<f64>) -> Self {
        assert_eq!(potential.len(), self.grid.len(), "potential length");
        self.potential = potential;
        self
    }

    /// Replace the cubic coefficient `κ` (`+1` focusing, `−1` defocusing, `0` linear).
    #[must_use]
    pub fn with_nonlinearity(mut self, kappa: f64) -> Self {
        self.nonlinearity = kappa;
        self
    }

    /// Number of grid points.
    pub fn len(&self) -> usize {
        self.grid.len()
    }

    /// Whether the grid is empty.
    pub fn is_empty(&self) -> bool {
        self.grid.is_empty()
    }

    /// The grid (wavenumbers and FFT plans).
    pub fn grid(&self) -> &SpectralGrid {
        &self.grid
    }

    /// The potential `V(x)` at the grid points.
    pub fn potential(&self) -> &[f64] {
        &self.potential
    }

    /// The cubic coefficient `κ`.
    pub fn nonlinearity(&self) -> f64 {
        self.nonlinearity
    }

    /// Spectral second derivative `u_xx = F⁻¹{−κ_k² F{u}}` of a complex field.
    pub fn second_derivative(&self, u: &[C64]) -> Vec<C64> {
        let mut buf = u.to_vec();
        self.grid.fft_complex_in_place(&mut buf);
        for (c, &k) in buf.iter_mut().zip(self.grid.kappa()) {
            *c *= -k * k;
        }
        self.grid.ifft_complex_in_place(&mut buf);
        buf
    }

    /// Full Fourier-space right-hand side `û_t` (Codes 11.2 and 11.4).
    pub fn rhs_spectral(&self, uhat: &[C64]) -> Vec<C64> {
        let mut out = self.nonlinear_part(uhat);
        for ((o, c), &k) in out.iter_mut().zip(uhat).zip(self.grid.kappa()) {
            *o += C64::new(0.0, -0.5 * k * k) * c;
        }
        out
    }

    /// Non-dispersive part `−i F{V u} + iκ F{|u|² u}` of the right-hand side.
    fn nonlinear_part(&self, uhat: &[C64]) -> Vec<C64> {
        let mut u = uhat.to_vec();
        self.grid.ifft_complex_in_place(&mut u);
        for (z, &v) in u.iter_mut().zip(&self.potential) {
            let w = self.nonlinearity * z.norm_sqr() - v;
            *z *= C64::new(0.0, w);
        }
        self.grid.fft_complex_in_place(&mut u);
        u
    }

    /// Solve from `u0` and return `u(x, t)` at each of `times` as columns (`n × m`),
    /// starting from `times[0]`. Each interval is split into equal steps no longer than
    /// `max_dt`.
    ///
    /// # Panics
    ///
    /// If `u0` has the wrong length, `max_dt` is not positive, or `times` decreases.
    pub fn solve(&self, u0: &[C64], times: &[f64], max_dt: f64) -> CMat {
        assert_eq!(u0.len(), self.len(), "u0 length differs from grid");
        assert!(max_dt > 0.0, "max_dt must be positive");
        let n = self.len();
        let mut out = CMat::zeros(n, times.len());
        let mut uhat = u0.to_vec();
        self.grid.fft_complex_in_place(&mut uhat);
        for (j, &t) in times.iter().enumerate() {
            if j > 0 {
                let span = t - times[j - 1];
                assert!(span >= 0.0, "times must be nondecreasing");
                let steps = (span / max_dt).ceil().max(1.0) as usize;
                let h = span / steps as f64;
                for _ in 0..steps {
                    uhat = self.lawson_rk4_step(&uhat, h);
                }
            }
            let mut u = uhat.clone();
            self.grid.ifft_complex_in_place(&mut u);
            for (i, z) in u.into_iter().enumerate() {
                out[(i, j)] = z;
            }
        }
        out
    }

    /// One step of integrating-factor RK4: the dispersion `e^{−iκ²h/2}` is exact.
    fn lawson_rk4_step(&self, uhat: &[C64], h: f64) -> Vec<C64> {
        let kappa = self.grid.kappa();
        let half: Vec<C64> = kappa.iter().map(|k| C64::cis(-0.25 * k * k * h)).collect();
        let full: Vec<C64> = half.iter().map(|e| e * e).collect();
        let scaled = |v: Vec<C64>| -> Vec<C64> { v.into_iter().map(|z| z * h).collect() };

        let a = scaled(self.nonlinear_part(uhat));
        let ua: Vec<C64> = (0..uhat.len())
            .map(|i| half[i] * (uhat[i] + 0.5 * a[i]))
            .collect();
        let b = scaled(self.nonlinear_part(&ua));
        let ub: Vec<C64> = (0..uhat.len())
            .map(|i| half[i] * uhat[i] + 0.5 * b[i])
            .collect();
        let c = scaled(self.nonlinear_part(&ub));
        let uc: Vec<C64> = (0..uhat.len())
            .map(|i| full[i] * uhat[i] + half[i] * c[i])
            .collect();
        let d = scaled(self.nonlinear_part(&uc));
        (0..uhat.len())
            .map(|i| {
                full[i] * uhat[i] + (full[i] * a[i] + 2.0 * half[i] * (b[i] + c[i]) + d[i]) / 6.0
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    fn centered_grid(n: usize, l: f64) -> Vec<f64> {
        (0..n).map(|i| -l / 2.0 + l * i as f64 / n as f64).collect()
    }

    #[test]
    fn soliton_only_rotates_its_phase() {
        // u = sech(x) e^{it/2} solves i u_t + ½ u_xx + |u|² u = 0, up to the
        // periodic truncation of the domain (sech(20) ≈ 4e-9).
        let (n, l) = (256, 40.0);
        let x = centered_grid(n, l);
        let u0: Vec<C64> = x.iter().map(|v| C64::new(1.0 / v.cosh(), 0.0)).collect();
        let t = 2.0 * PI;
        let u = Schrodinger::nls(n, l).solve(&u0, &[0.0, t], 0.01);
        for (i, v) in x.iter().enumerate() {
            let want = C64::cis(0.5 * t) / v.cosh();
            assert_relative_eq!(u[(i, 1)].re, want.re, epsilon = 1e-7);
            assert_relative_eq!(u[(i, 1)].im, want.im, epsilon = 1e-7);
        }
    }

    #[test]
    fn harmonic_ground_state_is_stationary() {
        // φ₀ = π^{-1/4} e^{−x²/2} has energy ½: u = φ₀ e^{−it/2}.
        let (n, l) = (256, 30.0);
        let x = centered_grid(n, l);
        let phi: Vec<f64> = x.iter().map(|v| (-0.5 * v * v).exp()).collect();
        let u0: Vec<C64> = phi.iter().map(|&p| C64::new(p, 0.0)).collect();
        let t = 3.0;
        let u = Schrodinger::harmonic(&x, l).solve(&u0, &[0.0, t], 0.01);
        for (i, p) in phi.iter().enumerate() {
            let want = C64::cis(-0.5 * t) * p;
            assert_relative_eq!(u[(i, 1)].re, want.re, epsilon = 1e-9);
            assert_relative_eq!(u[(i, 1)].im, want.im, epsilon = 1e-9);
        }
    }

    #[test]
    fn rhs_matches_book_formula_for_linear_case() {
        let (n, l) = (64, 10.0);
        let x = centered_grid(n, l);
        let s = Schrodinger::free(n, l);
        let u: Vec<C64> = x.iter().map(|v| C64::new((-v * v).exp(), 0.0)).collect();
        let mut uhat = u.clone();
        s.grid().fft_complex_in_place(&mut uhat);
        // −(i/2) κ² û, transformed back, equals (i/2) u_xx.
        let mut rhs = s.rhs_spectral(&uhat);
        s.grid().ifft_complex_in_place(&mut rhs);
        let uxx = s.second_derivative(&u);
        for (r, d) in rhs.iter().zip(&uxx) {
            assert_relative_eq!(r.im, 0.5 * d.re, epsilon = 1e-10);
            assert_relative_eq!(r.re, -0.5 * d.im, epsilon = 1e-10);
        }
    }
}
