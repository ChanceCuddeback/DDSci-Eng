//! Galerkin projection onto POD modes (Sections 11.2–11.3).
//!
//! Substituting `u ≈ Ψ a` into `u_t = L u + N(u)` and multiplying by `Ψ*` gives the
//! reduced system (Eq. 11.21)
//!
//! ```text
//! ȧ = Ψ* L Ψ a + Ψ* N(Ψ a).
//! ```
//!
//! The linear part reduces once to an `r × r` matrix ([`reduce_operator`]). For the
//! cubic nonlinearity `N(u) = γ |u|² u` of the NLS, the projection is a polynomial in
//! `a`, so it too can be precomputed offline, as the rank-4 tensor
//! `T_jklm = Σ_x ψ̄_j ψ̄_k ψ_l ψ_m` ([`CubicTensor`]); after that no step of the ROM
//! touches the `n`-dimensional grid. (Chapter 12's gappy POD / DEIM handles
//! nonlinearities that are not polynomial.)
//!
//! The book writes the `r = 1` and `r = 2` NLS models out by hand (Eqs. 11.33–11.45),
//! with coefficients normalized by `⟨ψ_j, ψ_j⟩` and products such as `|ψ₁|²ψ₂²` that
//! assume real modes. POD modes of complex data are complex; [`GalerkinRom`] uses the
//! general projection `Ψ*`, which reduces to the book's expressions when the modes
//! are real and orthonormal.

use skeg_lab_core::faer::traits::ComplexField;
use skeg_lab_core::faer::{Mat, MatRef};
use skeg_lab_core::{C64, Error, Result};
use skeg_lab_dynamics::{Dynamics, rk4_step};
use skeg_lab_spectral::{CMat, Schrodinger};

/// Apply a linear map, given as a function on vectors, to every column of `modes`:
/// e.g. `L Ψ` from a spectral derivative.
///
/// # Panics
///
/// If `f` returns a vector whose length differs from `modes.nrows()`.
pub fn apply_columns<T: ComplexField>(
    modes: MatRef<'_, T>,
    mut f: impl FnMut(&[T]) -> Vec<T>,
) -> Mat<T> {
    let n = modes.nrows();
    let mut out = Mat::<T>::zeros(n, modes.ncols());
    let mut col = Vec::with_capacity(n);
    for j in 0..modes.ncols() {
        col.clear();
        col.extend((0..n).map(|i| modes[(i, j)].clone()));
        let image = f(&col);
        assert_eq!(image.len(), n, "the map must preserve the dimension");
        for (i, v) in image.into_iter().enumerate() {
            out[(i, j)] = v;
        }
    }
    out
}

/// The reduced linear operator `Ψ* (L Ψ)` (`r × r`) from the modes `Ψ` and their
/// images `L Ψ` (both `n × r`).
pub fn reduce_operator<T: ComplexField>(
    modes: MatRef<'_, T>,
    l_modes: MatRef<'_, T>,
) -> Result<Mat<T>> {
    if modes.nrows() != l_modes.nrows() || modes.ncols() != l_modes.ncols() {
        return Err(Error::Dimension(format!(
            "modes are {}x{} but L·modes is {}x{}",
            modes.nrows(),
            modes.ncols(),
            l_modes.nrows(),
            l_modes.ncols()
        )));
    }
    Ok(modes.adjoint() * l_modes)
}

/// The projected cubic term `Ψ* (|Ψa|² Ψa)`, precomputed as
/// `T_jklm = Σ_x ψ̄_j ψ̄_k ψ_l ψ_m` so that `[Ψ*(|u|²u)]_j = Σ_klm T_jklm ā_k a_l a_m`.
#[derive(Clone, Debug)]
pub struct CubicTensor {
    r: usize,
    /// `T_jklm` at index `j + r (k + r (l + r m))`.
    data: Vec<C64>,
}

impl CubicTensor {
    /// Tensor for the modes `Ψ` (`n × r`). Costs `O(n r⁴)` once.
    pub fn new(modes: MatRef<'_, C64>) -> Self {
        let (n, r) = (modes.nrows(), modes.ncols());
        let mut data = vec![C64::new(0.0, 0.0); r.pow(4)];
        for x in 0..n {
            let psi: Vec<C64> = (0..r).map(|j| modes[(x, j)]).collect();
            for m in 0..r {
                for l in 0..r {
                    let lm = psi[l] * psi[m];
                    for k in 0..r {
                        let klm = psi[k].conj() * lm;
                        for j in 0..r {
                            data[j + r * (k + r * (l + r * m))] += psi[j].conj() * klm;
                        }
                    }
                }
            }
        }
        Self { r, data }
    }

    /// Number of modes `r`.
    pub fn rank(&self) -> usize {
        self.r
    }

    /// `T_jklm`.
    pub fn get(&self, j: usize, k: usize, l: usize, m: usize) -> C64 {
        let r = self.r;
        self.data[j + r * (k + r * (l + r * m))]
    }

    /// `[Ψ*(|Ψa|² Ψa)]_j = Σ_klm T_jklm ā_k a_l a_m`.
    ///
    /// # Panics
    ///
    /// If `a.len()` differs from the rank.
    pub fn apply(&self, a: &[C64]) -> Vec<C64> {
        let r = self.r;
        assert_eq!(a.len(), r, "coefficient length differs from rank");
        let mut out = vec![C64::new(0.0, 0.0); r];
        let mut idx = 0;
        for &am in a {
            for &al in a {
                let lm = al * am;
                for ak in a {
                    let klm = ak.conj() * lm;
                    for o in &mut out {
                        *o += self.data[idx] * klm;
                        idx += 1;
                    }
                }
            }
        }
        out
    }
}

/// Galerkin ROM `ȧ = A a + γ Ψ*(|Ψa|² Ψa)` for complex modal coefficients `a ∈ ℂʳ`.
///
/// Implements [`Dynamics`] on the real state `[Re a; Im a]` (length `2r`), so any
/// `skeg-lab-dynamics` integrator applies; [`GalerkinRom::solve`] samples it with RK4.
#[derive(Clone, Debug)]
pub struct GalerkinRom {
    linear: CMat,
    cubic: Option<(C64, CubicTensor)>,
}

impl GalerkinRom {
    /// Linear ROM `ȧ = A a` with the reduced operator `A` (`r × r`), e.g. from
    /// [`reduce_operator`].
    ///
    /// # Panics
    ///
    /// If `a` is not square.
    pub fn linear(a: CMat) -> Self {
        assert_eq!(a.nrows(), a.ncols(), "reduced operator must be square");
        Self {
            linear: a,
            cubic: None,
        }
    }

    /// Add the cubic term `γ Ψ*(|Ψa|² Ψa)` for the modes `Ψ` (`n × r`).
    pub fn with_cubic(mut self, gamma: C64, modes: MatRef<'_, C64>) -> Result<Self> {
        if modes.ncols() != self.rank() {
            return Err(Error::Dimension(format!(
                "{} modes for a rank-{} ROM",
                modes.ncols(),
                self.rank()
            )));
        }
        self.cubic = Some((gamma, CubicTensor::new(modes)));
        Ok(self)
    }

    /// POD-Galerkin model of `i u_t + ½ u_xx − V u + κ|u|² u = 0` on the modes `Ψ`:
    /// `A = Ψ* ((i/2) ∂ₓₓ − iV) Ψ` (spectral derivative) and `γ = iκ`. For the NLS
    /// with `r = 1, 2` this is Eqs. 11.34 and 11.43.
    pub fn schrodinger(eq: &Schrodinger, modes: MatRef<'_, C64>) -> Result<Self> {
        if modes.nrows() != eq.len() {
            return Err(Error::Dimension(format!(
                "modes have {} rows for a {}-point grid",
                modes.nrows(),
                eq.len()
            )));
        }
        let half_i = C64::new(0.0, 0.5);
        let l_modes = apply_columns(modes, |psi| {
            eq.second_derivative(psi)
                .into_iter()
                .zip(psi)
                .zip(eq.potential())
                .map(|((d, p), &v)| half_i * d - C64::new(0.0, v) * p)
                .collect()
        });
        let rom = Self::linear(reduce_operator(modes, l_modes.as_ref())?);
        if eq.nonlinearity() == 0.0 {
            Ok(rom)
        } else {
            rom.with_cubic(C64::new(0.0, eq.nonlinearity()), modes)
        }
    }

    /// Number of modes `r`.
    pub fn rank(&self) -> usize {
        self.linear.nrows()
    }

    /// The reduced linear operator `A`.
    pub fn linear_operator(&self) -> &CMat {
        &self.linear
    }

    /// The cubic coefficient `γ` and tensor, if any.
    pub fn cubic(&self) -> Option<&(C64, CubicTensor)> {
        self.cubic.as_ref()
    }

    /// `ȧ` at `a`.
    ///
    /// # Panics
    ///
    /// If `a.len()` differs from the rank.
    pub fn rhs(&self, a: &[C64]) -> Vec<C64> {
        let r = self.rank();
        assert_eq!(a.len(), r, "coefficient length differs from rank");
        let mut out: Vec<C64> = (0..r)
            .map(|i| (0..r).map(|j| self.linear[(i, j)] * a[j]).sum())
            .collect();
        if let Some((gamma, tensor)) = &self.cubic {
            for (o, c) in out.iter_mut().zip(tensor.apply(a)) {
                *o += gamma * c;
            }
        }
        out
    }

    /// Integrate from `a0` with RK4 and return `a(t)` at each of `times` as columns
    /// (`r × m`), starting from `times[0]`; each interval is split into equal steps no
    /// longer than `max_dt`.
    ///
    /// # Panics
    ///
    /// If `a0` has the wrong length, `max_dt` is not positive, or `times` decreases.
    pub fn solve(&self, a0: &[C64], times: &[f64], max_dt: f64) -> CMat {
        let r = self.rank();
        assert_eq!(a0.len(), r, "a0 length differs from rank");
        assert!(max_dt > 0.0, "max_dt must be positive");
        let mut state: Vec<f64> = a0
            .iter()
            .map(|z| z.re)
            .chain(a0.iter().map(|z| z.im))
            .collect();
        let mut out = CMat::zeros(r, times.len());
        for (j, &t) in times.iter().enumerate() {
            if j > 0 {
                let span = t - times[j - 1];
                assert!(span >= 0.0, "times must be nondecreasing");
                let steps = (span / max_dt).ceil().max(1.0) as usize;
                let h = span / steps as f64;
                for s in 0..steps {
                    state = rk4_step(self, times[j - 1] + s as f64 * h, &state, &[], h);
                }
            }
            for i in 0..r {
                out[(i, j)] = C64::new(state[i], state[r + i]);
            }
        }
        out
    }
}

impl Dynamics for GalerkinRom {
    fn state_dim(&self) -> usize {
        2 * self.rank()
    }

    fn rhs(&self, _t: f64, x: &[f64], _u: &[f64], dx: &mut [f64]) {
        let r = self.rank();
        let a: Vec<C64> = (0..r).map(|i| C64::new(x[i], x[r + i])).collect();
        for (i, z) in Self::rhs(self, &a).into_iter().enumerate() {
            dx[i] = z.re;
            dx[r + i] = z.im;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Pod;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    fn centered_grid(n: usize, l: f64) -> Vec<f64> {
        (0..n).map(|i| -l / 2.0 + l * i as f64 / n as f64).collect()
    }

    #[test]
    fn cubic_tensor_matches_direct_projection() {
        let n = 40;
        let modes = Mat::from_fn(n, 3, |i, j| {
            let x = i as f64 / n as f64;
            C64::new((x * (j + 1) as f64).sin(), 0.3 * (x * j as f64).cos())
        });
        let a = [C64::new(0.3, -0.2), C64::new(-0.5, 0.1), C64::new(0.2, 0.4)];
        let u: Vec<C64> = (0..n)
            .map(|i| (0..3).map(|j| modes[(i, j)] * a[j]).sum())
            .collect();
        let nl: Vec<C64> = u.iter().map(|z| z * z.norm_sqr()).collect();
        let tensor = CubicTensor::new(modes.as_ref());
        for (j, got) in tensor.apply(&a).into_iter().enumerate() {
            let want: C64 = (0..n).map(|i| modes[(i, j)].conj() * nl[i]).sum();
            assert_relative_eq!(got.re, want.re, epsilon = 1e-12);
            assert_relative_eq!(got.im, want.im, epsilon = 1e-12);
        }
    }

    #[test]
    fn one_mode_nls_matches_closed_form() {
        // Eq. 11.36: with one real mode ψ, a(t) = a(0) exp(i(α/2 + β|a(0)|²) t),
        // α = ⟨ψ_xx, ψ⟩, β = ⟨|ψ|²ψ, ψ⟩ (ψ normalized).
        let (n, l) = (256, 40.0);
        let x = centered_grid(n, l);
        let eq = Schrodinger::nls(n, l);
        let norm = x.iter().map(|v| v.cosh().powi(-2)).sum::<f64>().sqrt();
        let psi = Mat::from_fn(n, 1, |i, _| C64::new(1.0 / x[i].cosh() / norm, 0.0));
        let rom = GalerkinRom::schrodinger(&eq, psi.as_ref()).unwrap();
        let col: Vec<C64> = (0..n).map(|i| psi[(i, 0)]).collect();
        let alpha: f64 = eq
            .second_derivative(&col)
            .iter()
            .zip(&col)
            .map(|(d, p)| (d * p.conj()).re)
            .sum();
        let beta: f64 = col.iter().map(|p| p.norm_sqr().powi(2)).sum();
        let a0 = C64::new(norm, 0.0);
        let t = 2.0 * PI;
        let got = rom.solve(&[a0], &[0.0, t], 1e-3)[(0, 1)];
        let want = a0 * C64::cis((0.5 * alpha + beta * a0.norm_sqr()) * t);
        assert_relative_eq!(got.re, want.re, epsilon = 1e-9);
        assert_relative_eq!(got.im, want.im, epsilon = 1e-9);
    }

    #[test]
    fn linear_rom_on_exact_modes_is_exact() {
        // The harmonic oscillator's dynamics stay in the span of the eigenmodes, so
        // a Galerkin ROM on modes spanning the data reproduces the full solution.
        let (n, l) = (256, 30.0);
        let x = centered_grid(n, l);
        let eq = Schrodinger::harmonic(&x, l);
        let u0: Vec<C64> = x
            .iter()
            .map(|v| C64::new((-0.2 * v * v).exp(), 0.0))
            .collect();
        let times: Vec<f64> = (0..=20).map(|k| 0.25 * f64::from(k)).collect();
        let full = eq.solve(&u0, &times, 0.01);
        let pod = Pod::new(full.as_ref()).unwrap();
        let r = 20;
        let rom = GalerkinRom::schrodinger(&eq, pod.basis(r)).unwrap();
        assert!(rom.cubic().is_none());
        let a0: Vec<C64> = (0..r)
            .map(|j| (0..n).map(|i| pod.modes[(i, j)].conj() * u0[i]).sum())
            .collect();
        let a = rom.solve(&a0, &times, 0.01);
        let approx = pod.reconstruct(a.as_ref());
        let err = (approx - &full).norm_l2() / full.norm_l2();
        assert!(err < 1e-6, "relative error {err}");
    }

    #[test]
    fn dimension_errors() {
        let modes = CMat::zeros(10, 2);
        let l = CMat::zeros(10, 3);
        assert!(reduce_operator(modes.as_ref(), l.as_ref()).is_err());
        let rom = GalerkinRom::linear(CMat::zeros(3, 3));
        assert!(rom.with_cubic(C64::new(0.0, 1.0), modes.as_ref()).is_err());
        assert!(GalerkinRom::schrodinger(&Schrodinger::nls(12, 1.0), modes.as_ref()).is_err());
    }
}
