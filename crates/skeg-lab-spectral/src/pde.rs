//! Spectral solvers for periodic 1-D PDEs (Section 2.3).
//!
//! Each PDE implements [`Dynamics`] with a pseudo-spectral right-hand side in the
//! spatial domain (derivatives via FFT, nonlinear products pointwise), so it can be
//! integrated with any `skeg-lab-dynamics` integrator. The two linear ones are diagonal in
//! Fourier space and also offer an exact solution, which is what the book's notebooks
//! compute (with an adaptive ODE solver) for the heat and wave examples.
//!
//! Solutions are returned with **states as columns**: `n_x × n_t`.

use skeg_lab_core::{C64, Mat};
use skeg_lab_dynamics::Dynamics;

use crate::derivative::SpectralGrid;

/// Heat equation `u_t = α² u_xx` on a periodic domain (Eq. 2.52).
#[derive(Clone, Debug)]
pub struct Heat {
    /// Thermal diffusivity `α`.
    pub alpha: f64,
    grid: SpectralGrid,
}

impl Heat {
    /// Heat equation with diffusivity `alpha` on `n` points over length `length`.
    pub fn new(alpha: f64, n: usize, length: f64) -> Self {
        Self {
            alpha,
            grid: SpectralGrid::new(n, length),
        }
    }

    /// Exact solution at each of `times`: `û_k(t) = e^{−α²κ_k² t} û_k(0)`.
    pub fn solve(&self, u0: &[f64], times: &[f64]) -> Mat {
        let a2 = self.alpha * self.alpha;
        solve_diagonal(&self.grid, u0, times, |k, t| {
            C64::new((-a2 * k * k * t).exp(), 0.0)
        })
    }
}

impl Dynamics for Heat {
    fn state_dim(&self) -> usize {
        self.grid.len()
    }

    fn rhs(&self, _t: f64, x: &[f64], _u: &[f64], dx: &mut [f64]) {
        let a2 = self.alpha * self.alpha;
        for (d, v) in dx.iter_mut().zip(self.grid.derivative(x, 2)) {
            *d = a2 * v;
        }
    }
}

/// One-way wave (advection) equation `u_t + c u_x = 0` on a periodic domain: the
/// book's "wave equation" example (Eq. 2.57), whose solution is `u0` translated at
/// speed `c`.
#[derive(Clone, Debug)]
pub struct Advection {
    /// Wave speed `c`.
    pub c: f64,
    grid: SpectralGrid,
}

impl Advection {
    /// Advection at speed `c` on `n` points over length `length`.
    pub fn new(c: f64, n: usize, length: f64) -> Self {
        Self {
            c,
            grid: SpectralGrid::new(n, length),
        }
    }

    /// Exact solution at each of `times`: `û_k(t) = e^{−icκ_k t} û_k(0)`.
    pub fn solve(&self, u0: &[f64], times: &[f64]) -> Mat {
        let c = self.c;
        solve_diagonal(&self.grid, u0, times, |k, t| C64::cis(-c * k * t))
    }
}

impl Dynamics for Advection {
    fn state_dim(&self) -> usize {
        self.grid.len()
    }

    fn rhs(&self, _t: f64, x: &[f64], _u: &[f64], dx: &mut [f64]) {
        for (d, v) in dx.iter_mut().zip(self.grid.derivative(x, 1)) {
            *d = -self.c * v;
        }
    }
}

/// Viscous Burgers' equation `u_t + u u_x = ν u_xx` on a periodic domain (Eq. 2.59),
/// solved pseudo-spectrally: derivatives in Fourier space, the product `u u_x` in
/// physical space.
#[derive(Clone, Debug)]
pub struct Burgers {
    /// Viscosity `ν`.
    pub nu: f64,
    grid: SpectralGrid,
}

impl Burgers {
    /// Burgers' equation with viscosity `nu` on `n` points over length `length`.
    pub fn new(nu: f64, n: usize, length: f64) -> Self {
        Self {
            nu,
            grid: SpectralGrid::new(n, length),
        }
    }
}

impl Dynamics for Burgers {
    fn state_dim(&self) -> usize {
        self.grid.len()
    }

    fn rhs(&self, _t: f64, x: &[f64], _u: &[f64], dx: &mut [f64]) {
        let uhat = self.grid.fft(x);
        let ux = self.grid.derivative_of_spectrum(&uhat, 1);
        let uxx = self.grid.derivative_of_spectrum(&uhat, 2);
        for (((d, &u), du), ddu) in dx.iter_mut().zip(x).zip(ux).zip(uxx) {
            *d = -u * du + self.nu * ddu;
        }
    }
}

/// `u(t) = Re F⁻¹{ g(κ, t) · F{u0} }` for every `t`, as columns.
fn solve_diagonal(
    grid: &SpectralGrid,
    u0: &[f64],
    times: &[f64],
    gain: impl Fn(f64, f64) -> C64,
) -> Mat {
    let u0hat = grid.fft(u0);
    let mut out = Mat::zeros(u0.len(), times.len());
    for (j, &t) in times.iter().enumerate() {
        let uhat: Vec<C64> = u0hat
            .iter()
            .zip(grid.kappa())
            .map(|(c, &k)| c * gain(k, t))
            .collect();
        for (i, v) in grid.ifft_real(uhat).into_iter().enumerate() {
            out[(i, j)] = v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use skeg_lab_dynamics::rk4;
    use std::f64::consts::PI;

    fn grid(n: usize, l: f64) -> Vec<f64> {
        (0..n).map(|i| l * i as f64 / n as f64).collect()
    }

    #[test]
    fn heat_mode_decays_exponentially() {
        let (n, l, alpha) = (64, 2.0 * PI, 0.5);
        let x = grid(n, l);
        let u0: Vec<f64> = x.iter().map(|t| (2.0 * t).sin()).collect();
        let heat = Heat::new(alpha, n, l);
        let u = heat.solve(&u0, &[0.0, 1.0]);
        let decay = (-alpha * alpha * 4.0_f64).exp();
        for (i, v) in u0.iter().enumerate() {
            assert_relative_eq!(u[(i, 1)], v * decay, epsilon = 1e-12);
        }
        // RK4 on the spatial right-hand side agrees with the exact solution.
        let traj = rk4(&heat, &u0, 0.01, 100);
        let last = traj.x.last().unwrap();
        for (i, v) in last.iter().enumerate() {
            assert_relative_eq!(*v, u[(i, 1)], epsilon = 1e-8);
        }
    }

    #[test]
    fn advection_translates() {
        let (n, l, c) = (128, 10.0, 2.0);
        let x = grid(n, l);
        // Periodic Gaussian bump centered at 4 (images at ±L keep it smooth across the wrap).
        let bump = |s: f64| {
            (-2..=2)
                .map(|m| (-(s - 4.0 - f64::from(m) * l).powi(2)).exp())
                .sum::<f64>()
        };
        let u0: Vec<f64> = x.iter().map(|&s| bump(s)).collect();
        // After t = 1 the profile has moved by c·t = 2.
        let u = Advection::new(c, n, l).solve(&u0, &[1.0]);
        for (i, &s) in x.iter().enumerate() {
            assert_relative_eq!(u[(i, 0)], bump(s - 2.0), epsilon = 1e-10);
        }
    }

    #[test]
    fn burgers_conserves_mass() {
        let (n, l) = (128, 2.0 * PI);
        let x = grid(n, l);
        let u0: Vec<f64> = x.iter().map(|t| 1.0 + 0.3 * t.sin()).collect();
        let b = Burgers::new(0.05, n, l);
        let traj = rk4(&b, &u0, 1e-3, 500);
        let mass = |u: &[f64]| u.iter().sum::<f64>();
        assert_relative_eq!(mass(traj.x.last().unwrap()), mass(&u0), epsilon = 1e-9);
    }
}
