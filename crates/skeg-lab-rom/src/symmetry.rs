//! Translation invariance and how to factor it out (Section 11.5).
//!
//! A pulse moving across the domain has no fixed spatial correlation, so its POD
//! spreads over many Fourier-like modes (Figs 11.7–11.8). Writing
//! `u(x, t) = v(x − c(t))` and estimating `c(t)`, here by the center of mass as
//! the book suggests, then shifting each snapshot back, restores a low-rank
//! description of `v`.

use skeg_lab_core::{C64, Error, Mat, MatRef, Result};
use skeg_lab_spectral::SpectralGrid;

/// Center of mass `Σ x |u| / Σ |u|` of a profile sampled at `x`.
///
/// # Panics
///
/// If `x` and `u` differ in length.
pub fn center_of_mass(x: &[f64], u: &[f64]) -> f64 {
    assert_eq!(x.len(), u.len(), "x and u lengths differ");
    let mass: f64 = u.iter().map(|v| v.abs()).sum();
    let moment: f64 = x.iter().zip(u).map(|(xi, v)| xi * v.abs()).sum();
    moment / mass.max(f64::MIN_POSITIVE)
}

/// `u(x − shift)` for `u` sampled on a periodic grid of `u.len()` points spanning
/// length `period`, by multiplying the spectrum by `e^{−iκ·shift}` (exact for
/// band-limited signals; any shift, not just whole grid cells).
pub fn shift_periodic(u: &[f64], shift: f64, period: f64) -> Vec<f64> {
    let grid = SpectralGrid::new(u.len(), period);
    shift_on(&grid, u, shift)
}

fn shift_on(grid: &SpectralGrid, u: &[f64], shift: f64) -> Vec<f64> {
    let n = u.len();
    let mut uhat = grid.fft(u);
    for (c, &k) in uhat.iter_mut().zip(grid.kappa()) {
        *c *= C64::cis(-k * shift);
    }
    // The Nyquist mode of a real signal cannot carry a fractional shift and stay
    // real; drop it (it is negligible for resolved data).
    if n % 2 == 0 && n > 0 {
        uhat[n / 2] = C64::new(0.0, 0.0);
    }
    grid.ifft_real(uhat)
}

/// Factor out translation: estimate each snapshot's position `c(t)` by
/// [`center_of_mass`] and shift it to `reference` (Eq. 11.72). Returns the aligned
/// snapshots and the positions.
///
/// The grid `x` is uniform with spacing `dx`, treated as periodic with period
/// `n · dx`; the data should be negligible near the ends, as for a localized pulse.
pub fn align_translation(
    x: &[f64],
    snapshots: MatRef<'_>,
    reference: f64,
) -> Result<(Mat, Vec<f64>)> {
    let n = x.len();
    if snapshots.nrows() != n || n < 2 {
        return Err(Error::Dimension(format!(
            "{} grid points for snapshots with {} rows",
            n,
            snapshots.nrows()
        )));
    }
    let period = n as f64 * (x[1] - x[0]);
    let grid = SpectralGrid::new(n, period);
    let mut aligned = Mat::zeros(n, snapshots.ncols());
    let mut positions = Vec::with_capacity(snapshots.ncols());
    for j in 0..snapshots.ncols() {
        let col: Vec<f64> = (0..n).map(|i| snapshots[(i, j)]).collect();
        let c = center_of_mass(x, &col);
        positions.push(c);
        for (i, v) in shift_on(&grid, &col, reference - c).into_iter().enumerate() {
            aligned[(i, j)] = v;
        }
    }
    Ok((aligned, positions))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn grid(n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n)
            .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
            .collect()
    }

    #[test]
    fn spectral_shift_moves_a_gaussian() {
        let x = grid(256, -20.0, 20.0);
        let dx = x[1] - x[0];
        let u: Vec<f64> = x.iter().map(|v| (-(v + 3.0).powi(2)).exp()).collect();
        let s = shift_periodic(&u, 4.3, 256.0 * dx);
        for (xi, si) in x.iter().zip(&s) {
            assert_relative_eq!(*si, (-(xi - 1.3).powi(2)).exp(), epsilon = 1e-10);
        }
        assert_relative_eq!(center_of_mass(&x, &u), -3.0, epsilon = 1e-10);
    }

    #[test]
    fn aligned_translating_wave_has_rank_one() {
        // The book's Code 11.5 wave u = exp(−(x + 15 − c t)²).
        let x = grid(200, -20.0, 20.0);
        let t = grid(41, 0.0, 10.0);
        let data = Mat::from_fn(200, 41, |i, j| (-(x[i] + 15.0 - 3.0 * t[j]).powi(2)).exp());
        let (aligned, c) = align_translation(&x, data.as_ref(), 0.0).unwrap();
        for (cj, tj) in c.iter().zip(&t) {
            assert_relative_eq!(*cj, 3.0 * tj - 15.0, epsilon = 1e-6);
        }
        let s = aligned.singular_values().unwrap();
        assert!(s[1] / s[0] < 1e-5, "σ₂/σ₁ = {}", s[1] / s[0]);
        assert!(align_translation(&x[..10], data.as_ref(), 0.0).is_err());
    }
}
