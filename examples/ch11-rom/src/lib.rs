//! Shared set-ups for the Chapter 11 (1st edition, reduced-order models) examples:
//! the grids and simulations of Codes 11.1–11.6, used by the binaries and by the
//! comparison tests.

use skeg_lab::Mat;
use skeg_lab::core::C64;
use skeg_lab::core::grid::linspace;
use skeg_lab::plot::{Colormap, LinePlot, Series};
use skeg_lab::rom::{GalerkinRom, Pod};
use skeg_lab::spectral::{CMat, Schrodinger};

/// `output/ch11/<name>`.
pub fn figure_path(name: &str) -> std::path::PathBuf {
    skeg_lab_examples::output_path("ch11", name)
}

/// `n` points of a periodic grid on `[−L/2, L/2)`: MATLAB's
/// `x2 = linspace(-L/2, L/2, n+1); x = x2(1:n)`.
pub fn periodic_grid(length: f64, n: usize) -> Vec<f64> {
    let mut x = linspace(-length / 2.0, length / 2.0, n + 1);
    x.pop();
    x
}

/// A full-order PDE solution with states as columns.
#[derive(Clone, Debug)]
pub struct Simulation {
    /// Grid points, length `n`.
    pub x: Vec<f64>,
    /// Sample times, length `m`.
    pub t: Vec<f64>,
    /// `u(x, t)`, `n × m`.
    pub u: CMat,
    /// The equation that produced it.
    pub eq: Schrodinger,
}

impl Simulation {
    /// `|u(x, t)|` as a real matrix.
    pub fn magnitude(&self) -> Mat {
        abs(&self.u)
    }
}

/// Entry-wise modulus of a complex matrix.
pub fn abs(u: &CMat) -> Mat {
    Mat::from_fn(u.nrows(), u.ncols(), |i, j| u[(i, j)].norm())
}

/// Entry-wise real part of a complex matrix.
pub fn real(u: &CMat) -> Mat {
    Mat::from_fn(u.nrows(), u.ncols(), |i, j| u[(i, j)].re)
}

/// Integration step for the Schrödinger solvers. Integrating-factor RK4 is fourth
/// order: at this step the `N = 2` breather is converged to about 1e-9 (relative).
pub const MAX_DT: f64 = 5e-4;

/// The quantum harmonic oscillator of Code 11.1: `L = 30`, `n = 512`,
/// `t = 0:0.2:20` (101 snapshots), `u(x, 0) = exp(−0.2 (x − x0)²)`.
pub fn harmonic_oscillator(x0: f64) -> Simulation {
    let (length, n) = (30.0, 512);
    let x = periodic_grid(length, n);
    let t: Vec<f64> = (0..=100).map(|k| 0.2 * f64::from(k)).collect();
    let eq = Schrodinger::harmonic(&x, length);
    let u0: Vec<C64> = x
        .iter()
        .map(|v| C64::new((-0.2 * (v - x0).powi(2)).exp(), 0.0))
        .collect();
    let u = eq.solve(&u0, &t, MAX_DT);
    Simulation { x, t, u, eq }
}

/// The NLS soliton of Code 11.3: `L = 40`, `n = 512`, 21 snapshots on `[0, 2π]`,
/// `u(x, 0) = N sech(x)`.
pub fn soliton(order: f64, times: &[f64]) -> Simulation {
    let (length, n) = (40.0, 512);
    let x = periodic_grid(length, n);
    let eq = Schrodinger::nls(n, length);
    let u0 = soliton_initial(order, &x);
    let u = eq.solve(&u0, times, MAX_DT);
    Simulation {
        x,
        t: times.to_vec(),
        u,
        eq,
    }
}

/// POD-Galerkin prediction `Ψ a(t)` at `times` from the leading `r` modes of `pod`,
/// started from the projection of the simulation's initial state (Eq. 11.45).
pub fn rom_prediction(
    sim: &Simulation,
    pod: &Pod<C64>,
    r: usize,
    times: &[f64],
) -> skeg_lab::Result<CMat> {
    let basis = pod.basis(r);
    let rom = GalerkinRom::schrodinger(&sim.eq, basis)?;
    let u0 = column(&sim.u, 0);
    let a0: Vec<C64> = (0..r)
        .map(|j| (0..u0.len()).map(|i| basis[(i, j)].conj() * u0[i]).sum())
        .collect();
    let a = rom.solve(&a0, times, 1e-3);
    Ok(basis * a)
}

/// `N sech(x)` (Eq. 11.31).
pub fn soliton_initial(order: f64, x: &[f64]) -> Vec<C64> {
    x.iter().map(|v| C64::new(order / v.cosh(), 0.0)).collect()
}

/// The book's soliton sample times, `linspace(0, 2π, 21)`.
pub fn soliton_times() -> Vec<f64> {
    linspace(0.0, 2.0 * std::f64::consts::PI, 21)
}

/// The translating Gaussian of Code 11.5: `u = exp(−(x + 15 − c t)²)` with `c = 3`,
/// `x = linspace(−20, 20, 200)`, `t = linspace(0, 10, 41)`. Returns `(x, t, X)`.
pub fn translating_wave() -> (Vec<f64>, Vec<f64>, Mat) {
    let x = linspace(-20.0, 20.0, 200);
    let t = linspace(0.0, 10.0, 41);
    let c = 3.0;
    let data = Mat::from_fn(x.len(), t.len(), |i, j| {
        (-(x[i] + 15.0 - c * t[j]).powi(2)).exp()
    });
    (x, t, data)
}

/// Side `n` of the spiral-wave grid of Code 11.6.
pub const SPIRAL_N: usize = 100;

/// The rotating spiral of Code 11.6 at phase `phase`:
/// `tanh(r) cos(∠(x + iy) − r + phase) · exp(−0.01 r²)` on `linspace(−20, 20, 100)²`,
/// as an `n × n` matrix with `y` down the rows and `x` across the columns.
pub fn spiral(phase: f64) -> Mat {
    let x = linspace(-20.0, 20.0, SPIRAL_N);
    Mat::from_fn(SPIRAL_N, SPIRAL_N, |i, j| {
        let (xx, yy) = (x[j], x[i]);
        let r = xx.hypot(yy);
        r.tanh() * (yy.atan2(xx) - r + phase).cos() * (-0.01 * r * r).exp()
    })
}

/// Snapshot matrix (`n² × 100`) of the rotating spiral, phase `j/10` for
/// `j = 1, …, 100` as in Code 11.6, after applying `f` entry-wise (identity, `|·|` or
/// `(·)⁵` for Figs 11.10–11.13). Columns stack the image column by column (MATLAB's
/// `reshape`).
pub fn spiral_snapshots(f: impl Fn(f64) -> f64) -> Mat {
    let n2 = SPIRAL_N * SPIRAL_N;
    let mut data = Mat::zeros(n2, 100);
    for j in 0..100 {
        let img = spiral((j + 1) as f64 / 10.0);
        for c in 0..SPIRAL_N {
            for r in 0..SPIRAL_N {
                data[(r + c * SPIRAL_N, j)] = f(img[(r, c)]);
            }
        }
    }
    data
}

/// Unstack a column of [`spiral_snapshots`] into an image with `y` increasing upward.
pub fn spiral_image(column: &[f64]) -> Mat {
    let n = SPIRAL_N;
    Mat::from_fn(n, n, |i, j| column[(n - 1 - i) + j * n])
}

/// A "waterfall": the columns of `u` (sampled at `x`) offset upward by `offset · t`,
/// colored from early (dark) to late (light), standing in for the book's 3-D plots.
pub fn waterfall(x: &[f64], t: &[f64], u: &Mat, offset: f64) -> LinePlot {
    let mut plot = LinePlot::new();
    let last = t.last().copied().unwrap_or(1.0).max(f64::MIN_POSITIVE);
    for (j, &tj) in t.iter().enumerate() {
        let y: Vec<f64> = (0..x.len()).map(|i| u[(i, j)] + offset * tj).collect();
        plot = plot.series(
            Series::line(x, &y)
                .color(Colormap::Viridis.color(0.85 * tj / last))
                .width(1),
        );
    }
    plot
}

/// Multiply a complex mode by a unit phase so its largest entry is real and
/// positive: POD modes of complex data are defined only up to such a phase.
pub fn fix_phase(mode: &[C64]) -> Vec<C64> {
    let peak = mode
        .iter()
        .copied()
        .max_by(|a, b| a.norm().total_cmp(&b.norm()))
        .unwrap_or(C64::new(1.0, 0.0));
    let rot = if peak.norm() > 0.0 {
        peak.conj() / peak.norm()
    } else {
        C64::new(1.0, 0.0)
    };
    mode.iter().map(|z| z * rot).collect()
}

/// Column `j` of a complex matrix as a vector.
pub fn column(u: &CMat, j: usize) -> Vec<C64> {
    (0..u.nrows()).map(|i| u[(i, j)]).collect()
}

/// Fourier truncation of a real periodic signal: keep the wavenumbers `|k| ≤ kmax`
/// (`2 kmax + 1` modes) and transform back (Fig. 11.1c, d).
pub fn fourier_truncate(u: &[f64], kmax: usize) -> Vec<f64> {
    let n = u.len();
    let mut uhat = skeg_lab::spectral::fft(u);
    for (k, c) in uhat.iter_mut().enumerate() {
        let freq = if k <= n / 2 { k } else { n - k };
        // The Nyquist bin of an even-length signal is shared by ±n/2; keep it only
        // if every mode is kept.
        if freq > kmax || (n.is_multiple_of(2) && k == n / 2 && kmax < n / 2) {
            *c = C64::new(0.0, 0.0);
        }
    }
    skeg_lab::spectral::ifft(&uhat)
        .into_iter()
        .map(|z| z.re)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_grid_matches_matlab() {
        let x = periodic_grid(30.0, 512);
        assert_eq!(x.len(), 512);
        assert!((x[0] + 15.0).abs() < 1e-14);
        assert!((x[511] - (15.0 - 30.0 / 512.0)).abs() < 1e-12);
    }

    #[test]
    fn full_fourier_truncation_is_identity() {
        let x = periodic_grid(20.0, 80);
        let u: Vec<f64> = x.iter().map(|v| (-v * v).exp()).collect();
        let back = fourier_truncate(&u, 40);
        for (a, b) in u.iter().zip(&back) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn solver_step_is_converged() {
        // The N = 2 breather is the hardest case: halving MAX_DT must not move
        // the solution by more than 1e-8 (relative). The error is O(Δt⁴).
        let t = soliton_times();
        let coarse = soliton(2.0, &t).u;
        let length = 40.0;
        let x = periodic_grid(length, 512);
        let fine = Schrodinger::nls(512, length).solve(&soliton_initial(2.0, &x), &t, MAX_DT / 2.0);
        let err = (&coarse - &fine).norm_l2() / fine.norm_l2();
        println!("N = 2, MAX_DT vs MAX_DT/2: {err:.2e}");
        assert!(err < 1e-8, "{err}");
    }

    #[test]
    fn spiral_has_two_modes() {
        let x = spiral_snapshots(|v| v);
        let s = x.singular_values().unwrap();
        assert!(s[2] / s[0] < 1e-10);
    }
}
