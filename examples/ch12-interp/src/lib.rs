//! Shared setup for the Chapter 12 examples: the harmonic-oscillator basis and test
//! function of Secs. 12.1–12.4, the nonlinear Schrödinger (NLS) solver of Sec. 12.6,
//! and a few plotting helpers.

use std::f64::consts::PI;
use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rustfft::{Fft, FftPlanner};
use skeg_lab::core::C64;
use skeg_lab::core::stats::trapezoid_weights;
use skeg_lab::faer;
use skeg_lab::interp::{GappyFit, gappy_fit};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Colormap, ImagePlot, LinePlot, Series};
use skeg_lab::spectral::derivative::SpectralGrid;
use skeg_lab::{Mat, MatRef};

/// Complex matrix (NLS snapshots).
pub type CMat = faer::Mat<C64>;

/// Number of harmonic-oscillator modes used throughout Secs. 12.1–12.4.
pub const MODES: usize = 10;

/// `output/ch12/<name>`.
pub fn figure_path(name: &str) -> std::path::PathBuf {
    skeg_lab_examples::output_path("ch12", name)
}

/// Seeded RNG, so every run draws the same random sensors.
pub fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// The first ten Gauss–Hermite functions (Eqs. 11.25–11.26) on `x ∈ [−4, 4]`,
/// `Δx = 0.1` (81 points), computed as in Code 12.1: the `j`-th derivative of
/// `e^{−x²}` by FFT on `[−10, 10)`, times `(−1)ʲ (2ʲ j! √π)^{−1/2} e^{x²/2}`, then
/// restricted to `[−4, 4]`. Returns `(x, Ψ)` with `Ψ` of size `81 × 10`.
pub fn hermite_modes() -> (Vec<f64>, Mat) {
    let length = 20.0;
    let x2 = skeg_lab::core::grid::arange(-10.0, 10.0, 0.1);
    let n = x2.len();
    let grid = SpectralGrid::new(n, length);
    let ye: Vec<f64> = x2.iter().map(|x| (-x * x).exp()).collect();
    let mid = n / 2;
    let x = x2[mid - 40..=mid + 40].to_vec();
    let mut psi = Mat::zeros(x.len(), MODES);
    // 2ʲ j! and (−1)ʲ, updated as j grows.
    let (mut pow2_fact, mut sign) = (1.0, 1.0);
    for (j, order) in (0..MODES).zip(0u32..) {
        if j > 0 {
            pow2_fact *= 2.0 * j as f64;
            sign = -sign;
        }
        let yd = grid.derivative(&ye, order);
        let norm = sign / (pow2_fact * PI.sqrt()).sqrt();
        for (i, k) in (mid - 40..=mid + 40).enumerate() {
            psi[(i, j)] = norm * (x2[k] * x2[k] / 2.0).exp() * yd[k];
        }
    }
    (x, psi)
}

/// The same modes from the three-term recurrence
/// `ψ_{j+1} = √(2/(j+1)) x ψ_j − √(j/(j+1)) ψ_{j−1}`, `ψ₀ = π^{−1/4} e^{−x²/2}`
/// (exact up to rounding; used to check the FFT construction).
pub fn hermite_modes_exact(x: &[f64]) -> Mat {
    let mut psi = Mat::zeros(x.len(), MODES);
    for (i, &xi) in x.iter().enumerate() {
        let mut prev = 0.0;
        let mut cur = PI.powf(-0.25) * (-xi * xi / 2.0).exp();
        for j in 0..MODES {
            psi[(i, j)] = cur;
            let jf = j as f64;
            let next = (2.0 / (jf + 1.0)).sqrt() * xi * cur - (jf / (jf + 1.0)).sqrt() * prev;
            prev = cur;
            cur = next;
        }
    }
    psi
}

/// Test function `f(x) = exp(−(x − 0.5)²) + 3 exp(−2 (x + 1.5)²)` (Eq. 12.11).
pub fn test_function(x: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|&t| (-(t - 0.5).powi(2)).exp() + 3.0 * (-2.0 * (t + 1.5).powi(2)).exp())
        .collect()
}

/// The book's gappy fit (Code 12.3): trapezoidal weights on `x`, measurements of `f`
/// at `sensors`.
///
/// # Panics
///
/// If a sensor is out of range (the inputs are built by the examples).
pub fn book_gappy(psi: MatRef<'_>, x: &[f64], f: &[f64], sensors: &[usize]) -> GappyFit {
    let w = trapezoid_weights(x);
    let y: Vec<f64> = sensors.iter().map(|&i| f[i]).collect();
    gappy_fit(psi, sensors, &y, Some(&w)).expect("valid sensors")
}

/// `‖a − b‖₂`.
pub fn l2_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(p, q)| (p - q).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Matplotlib's `hot` colormap (black, red, yellow, white), sampled at 256 levels.
pub fn hot() -> Colormap {
    let rgb = Mat::from_fn(256, 3, |i, c| {
        let t = i as f64 / 255.0;
        let (start, width) = [(0.0, 0.365), (0.365, 0.381), (0.746, 0.254)][c];
        ((t - start) / width).clamp(0.0, 1.0)
    });
    Colormap::listed(rgb.as_ref())
}

/// Sensor masks as a black-on-white image (the book's `pcolor(-P)` panels): row `j`
/// is 0 (black) at each sensor of `rows[j]` and 1 (white) elsewhere.
pub fn sensor_image(rows: &[Vec<usize>], n: usize) -> ImagePlot {
    let mut img = Mat::from_fn(rows.len(), n, |_, _| 1.0);
    for (j, s) in rows.iter().enumerate() {
        for &i in s {
            img[(j, i)] = 0.0;
        }
    }
    ImagePlot::new(img).range(0.0, 1.0).stretch()
}

/// Pseudo-3-D waterfall (MATLAB's `waterfall`): curve `k` of `z` (column `k`) is drawn
/// against `x`, shifted right by `skew · t_k` and up by `rise · t_k`, so later curves
/// sit behind and above earlier ones.
pub fn waterfall(x: &[f64], t: &[f64], z: MatRef<'_>, skew: f64, rise: f64) -> LinePlot {
    let mut plot = LinePlot::new();
    for (k, &tk) in t.iter().enumerate().rev() {
        let xs: Vec<f64> = x.iter().map(|v| v + skew * tk).collect();
        let ys: Vec<f64> = (0..x.len()).map(|i| z[(i, k)] + rise * tk).collect();
        plot = plot.series(Series::line(&xs, &ys).color(RGBColor(0, 0, 0)).width(1));
    }
    plot
}

/// The NLS equation `i u_t + ½ u_xx + |u|² u = 0` (Eq. 11.29) on a periodic domain,
/// as in Codes 11.3–11.4 (`ch_pod_sol_rhs`): Fourier in space, here with a fourth-order
/// integrating-factor Runge–Kutta step in time (the linear part is integrated exactly,
/// which removes its stiffness). The notebook uses `odeint`.
#[derive(Clone)]
pub struct Nls {
    k: Vec<f64>,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

impl std::fmt::Debug for Nls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Nls")
            .field("n", &self.k.len())
            .finish_non_exhaustive()
    }
}

impl Nls {
    /// `n` points on a periodic domain of length `length`.
    pub fn new(n: usize, length: f64) -> Self {
        let mut planner = FftPlanner::new();
        Self {
            k: skeg_lab::spectral::derivative::wavenumbers(n, length),
            forward: planner.plan_fft_forward(n),
            inverse: planner.plan_fft_inverse(n),
        }
    }

    /// Angular wavenumbers in FFT order.
    pub fn wavenumbers(&self) -> &[f64] {
        &self.k
    }

    /// `F{|u|²u}` for a spectrum `û` (allocates).
    fn nonlinear(&self, uhat: &[C64]) -> Vec<C64> {
        let n = uhat.len() as f64;
        let mut u = uhat.to_vec();
        self.inverse.process(&mut u);
        for v in &mut u {
            *v /= n;
            *v *= v.norm_sqr();
        }
        self.forward.process(&mut u);
        u
    }

    /// Solution at each of `times` (which must start at 0 and increase), with
    /// `substeps` integrating-factor RK4 steps per output interval. Returns
    /// `n × len(times)` snapshots, states as columns (`X = usol.'`).
    ///
    /// # Panics
    ///
    /// If `u0` has the wrong length.
    pub fn solve(&self, u0: &[C64], times: &[f64], substeps: usize) -> CMat {
        let n = self.k.len();
        assert_eq!(u0.len(), n, "u0 length differs from the grid");
        let mut uhat = u0.to_vec();
        self.forward.process(&mut uhat);
        let mut out = CMat::zeros(n, times.len());
        let mut store = |col: usize, uhat: &[C64]| {
            let mut u = uhat.to_vec();
            self.inverse.process(&mut u);
            for (i, v) in u.into_iter().enumerate() {
                out[(i, col)] = v / n as f64;
            }
        };
        store(0, &uhat);
        for j in 1..times.len() {
            let dt = (times[j] - times[j - 1]) / substeps as f64;
            for _ in 0..substeps {
                uhat = self.if_rk4_step(&uhat, dt);
            }
            store(j, &uhat);
        }
        out
    }

    /// One step of `û_t = −½iκ² û + i F{|u|²u}` with the linear part integrated
    /// exactly (Cox–Matthews' integrating-factor RK4).
    fn if_rk4_step(&self, uhat: &[C64], dt: f64) -> Vec<C64> {
        let i = C64::new(0.0, 1.0);
        let e_half: Vec<C64> = self
            .k
            .iter()
            .map(|k| C64::cis(-0.25 * k * k * dt))
            .collect();
        let e_full: Vec<C64> = e_half.iter().map(|e| e * e).collect();
        let f = |v: &[C64]| -> Vec<C64> { self.nonlinear(v).into_iter().map(|c| i * c).collect() };
        let k1 = f(uhat);
        let a: Vec<C64> = (0..uhat.len())
            .map(|m| e_half[m] * (uhat[m] + 0.5 * dt * k1[m]))
            .collect();
        let k2 = f(&a);
        let b: Vec<C64> = (0..uhat.len())
            .map(|m| e_half[m] * uhat[m] + 0.5 * dt * k2[m])
            .collect();
        let k3 = f(&b);
        let c: Vec<C64> = (0..uhat.len())
            .map(|m| e_full[m] * uhat[m] + dt * e_half[m] * k3[m])
            .collect();
        let k4 = f(&c);
        (0..uhat.len())
            .map(|m| {
                e_full[m] * uhat[m]
                    + dt / 6.0 * (e_full[m] * k1[m] + 2.0 * e_half[m] * (k2[m] + k3[m]) + k4[m])
            })
            .collect()
    }

    /// `Ψᴴ L Ψ` for the linear operator `L = (i/2) ∂ₓₓ` (Code 12.15).
    pub fn projected_linear(&self, psi: faer::MatRef<'_, C64>) -> CMat {
        let (n, r) = (psi.nrows(), psi.ncols());
        let mut lxx = CMat::zeros(n, r);
        for j in 0..r {
            let mut v: Vec<C64> = psi.col(j).iter().copied().collect();
            self.forward.process(&mut v);
            for (c, k) in v.iter_mut().zip(&self.k) {
                *c *= -k * k;
            }
            self.inverse.process(&mut v);
            for (m, c) in v.into_iter().enumerate() {
                lxx[(m, j)] = c * C64::new(0.0, 0.5) / n as f64;
            }
        }
        psi.adjoint() * lxx
    }
}

/// Classical RK4 for a small complex ODE `ȧ = g(a)`, sampled at `times` with
/// `substeps` steps per interval. Returns one column per time.
pub fn rk4_complex(
    g: impl Fn(&[C64]) -> Vec<C64>,
    a0: &[C64],
    times: &[f64],
    substeps: usize,
) -> CMat {
    let r = a0.len();
    let mut out = CMat::zeros(r, times.len());
    let mut a = a0.to_vec();
    for (m, v) in a.iter().enumerate() {
        out[(m, 0)] = *v;
    }
    let axpy = |x: &[C64], h: f64, k: &[C64]| -> Vec<C64> {
        x.iter().zip(k).map(|(xi, ki)| xi + h * ki).collect()
    };
    for j in 1..times.len() {
        let dt = (times[j] - times[j - 1]) / substeps as f64;
        for _ in 0..substeps {
            let k1 = g(&a);
            let k2 = g(&axpy(&a, 0.5 * dt, &k1));
            let k3 = g(&axpy(&a, 0.5 * dt, &k2));
            let k4 = g(&axpy(&a, dt, &k3));
            for m in 0..r {
                a[m] += dt / 6.0 * (k1[m] + 2.0 * k2[m] + 2.0 * k3[m] + k4[m]);
            }
        }
        for (m, v) in a.iter().enumerate() {
            out[(m, j)] = *v;
        }
    }
    out
}

/// The NLS setup of Sec. 12.6: `n = 256` points on `[−20, 20)`, 61 snapshots on
/// `[0, 2π]`, initial condition `u0 = 2 sech x`.
#[derive(Debug)]
pub struct NlsSetup {
    /// Grid points.
    pub x: Vec<f64>,
    /// Snapshot times.
    pub t: Vec<f64>,
    /// Initial condition.
    pub u0: Vec<C64>,
    /// Solver.
    pub solver: Nls,
}

impl NlsSetup {
    /// The book's parameters.
    pub fn book() -> Self {
        let (length, n) = (40.0, 256);
        let x = skeg_lab::core::grid::linspace(-length / 2.0, length / 2.0, n + 1)[..n].to_vec();
        let t = skeg_lab::core::grid::linspace(0.0, 2.0 * PI, 61);
        let u0 = x.iter().map(|&s| C64::new(2.0 / s.cosh(), 0.0)).collect();
        Self {
            x,
            t,
            u0,
            solver: Nls::new(n, length),
        }
    }
}

/// Result of the POD–DEIM reduced-order model of Sec. 12.6.
#[derive(Debug)]
pub struct DeimRom {
    /// Full snapshots `X` (`n × m`).
    pub x_full: CMat,
    /// POD modes `Ψ` (`n × r`).
    pub psi: CMat,
    /// Nonlinear POD modes `Ξ_r` (`n × r`).
    pub xi: CMat,
    /// DEIM interpolation rows.
    pub deim: Vec<usize>,
    /// ROM reconstruction `Ψ a(t)` (`n × m`).
    pub x_rom: CMat,
}

/// Run Codes 12.10–12.18: snapshots, POD and nonlinear POD bases of rank `r`, DEIM
/// points, and the DEIM–Galerkin ROM integrated with RK4.
///
/// # Errors
///
/// If an SVD fails or the DEIM matrix is singular.
pub fn deim_rom(setup: &NlsSetup, r: usize, substeps: usize) -> skeg_lab::Result<DeimRom> {
    use skeg_lab::interp::{DeimInterpolant, deim, select_rows};
    let x_full = setup.solver.solve(&setup.u0, &setup.t, substeps);
    let psi = x_full.thin_svd()?.U().subcols(0, r).to_owned();
    let nl = CMat::from_fn(x_full.nrows(), x_full.ncols(), |i, j| {
        let u = x_full[(i, j)];
        C64::new(0.0, 1.0) * u.norm_sqr() * u
    });
    let xi = nl.thin_svd()?.U().subcols(0, r).to_owned();
    let idx = deim(xi.as_ref())?;
    let interp = DeimInterpolant::new(xi.as_ref(), &idx)?;
    let p_nl = interp.project(psi.as_ref());
    let p_psi = select_rows(psi.as_ref(), &idx);
    let l = setup.solver.projected_linear(psi.as_ref());
    let u0 = CMat::from_fn(setup.u0.len(), 1, |i, _| setup.u0[i]);
    let a0: Vec<C64> = (psi.adjoint() * u0).col(0).iter().copied().collect();
    let i = C64::new(0.0, 1.0);
    let rhs = |a: &[C64]| -> Vec<C64> {
        let am = CMat::from_fn(r, 1, |m, _| a[m]);
        let nvals = &p_psi * &am;
        let cubic = CMat::from_fn(nvals.nrows(), 1, |m, _| {
            let v = nvals[(m, 0)];
            v.norm_sqr() * v
        });
        let d = &l * &am + (&p_nl * cubic) * faer::Scale(i);
        d.col(0).iter().copied().collect()
    };
    let a = rk4_complex(rhs, &a0, &setup.t, substeps);
    let x_rom = &psi * &a;
    Ok(DeimRom {
        x_full,
        psi,
        xi,
        deim: idx,
        x_rom,
    })
}

/// Entry-wise modulus of a complex matrix.
pub fn modulus(a: faer::MatRef<'_, C64>) -> Mat {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].norm())
}

/// `rand(n,1) > 0.8`: each point measured with probability `p` (Code 12.3).
pub fn random_mask(n: usize, p: f64, rng: &mut StdRng) -> Vec<bool> {
    use rand::RngExt;
    (0..n).map(|_| rng.random::<f64>() > 1.0 - p).collect()
}

/// `randsample(n, k)`: `k` distinct indices from `0..n`, in random order.
pub fn randsample(n: usize, k: usize, rng: &mut StdRng) -> Vec<usize> {
    rand::seq::index::sample(rng, n, k).into_vec()
}

/// Bin centres and counts of an equal-width histogram over the data range
/// (`plt.hist(values, bins)`).
///
/// # Panics
///
/// If `bins` is zero.
pub fn histogram_bars(values: &[f64], bins: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(bins > 0, "need at least one bin");
    let (lo, hi) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let (lo, hi) = if hi > lo {
        (lo, hi)
    } else {
        (lo - 0.5, lo + 0.5)
    };
    let edges = skeg_lab::core::grid::linspace(lo, hi, bins + 1);
    let counts = skeg_lab::core::stats::histogram(values.iter().copied(), &edges);
    let centers = edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    (centers, counts)
}

/// Bars of `mean` with red error bars `mean ± spread` (`plt.bar(..., yerr=...)`).
pub fn bars_with_errors(labels: &[f64], mean: &[f64], spread: &[f64]) -> LinePlot {
    let mut plot =
        LinePlot::new().series(Series::bars(labels, mean).color(RGBColor(150, 150, 150)));
    for ((&x, &m), &s) in labels.iter().zip(mean).zip(spread) {
        if s > 0.0 {
            plot = plot.series(
                Series::line(&[x, x], &[m - s, m + s])
                    .color(RGBColor(220, 0, 0))
                    .width(2),
            );
        }
    }
    plot
}

/// Mean and (population) variance, `np.mean` and `np.var`.
pub fn mean_var(v: &[f64]) -> (f64, f64) {
    let m = skeg_lab::core::stats::mean(v.iter().copied());
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64;
    (m, var)
}

/// Gray used for the book's bar charts (`facecolor=(0.7, 0.7, 0.7)`).
pub const GRAY: RGBColor = RGBColor(179, 179, 179);

/// `0, 1, …, n−1` as `f64`, for bar charts against the index.
pub fn index_axis(n: usize) -> Vec<f64> {
    (0..n).map(|i| i as f64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_hermite_modes_match_recurrence() {
        let (x, psi) = hermite_modes();
        assert_eq!((x.len(), psi.ncols()), (81, 10));
        assert!((x[0] + 4.0).abs() < 1e-12 && (x[80] - 4.0).abs() < 1e-12);
        let exact = hermite_modes_exact(&x);
        // High-order FFT derivatives amplify rounding by |k|^9 and e^{x²/2} ≈ 3000 at
        // |x| = 4, so the book's construction is accurate to a few 1e-5 only.
        let err = (psi.as_ref() - exact.as_ref()).norm_max();
        assert!(err < 1e-4, "max deviation {err:e}");
    }

    #[test]
    fn nls_soliton_is_stationary_in_modulus() {
        // u0 = sech x is the fundamental soliton: |u| stays sech x, u = sech x · e^{it/2}.
        let nls = Nls::new(256, 40.0);
        let x = skeg_lab::core::grid::linspace(-20.0, 20.0, 257)[..256].to_vec();
        let u0: Vec<C64> = x.iter().map(|&s| C64::new(1.0 / s.cosh(), 0.0)).collect();
        let u = nls.solve(&u0, &[0.0, 1.0], 200);
        for (i, &s) in x.iter().enumerate() {
            let want = C64::cis(0.5) / s.cosh();
            assert!((u[(i, 1)] - want).norm() < 1e-8, "{i}: {}", u[(i, 1)]);
        }
    }
}
