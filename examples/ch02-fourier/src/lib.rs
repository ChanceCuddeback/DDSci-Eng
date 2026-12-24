//! Problem setups shared by the Chapter 2 binaries and the Python comparison tests:
//! the book's signals, grids and initial conditions, so both run identical cases.
//! The algorithms themselves live in `skeg_lab::spectral`.

use std::f64::consts::PI;

use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use skeg_lab::Mat;
use skeg_lab::core::grid::arange;
use skeg_lab::core::linalg::min_max;
use skeg_lab::core::matlab::load_mat;
use skeg_lab::dynamics::rk4;
use skeg_lab::plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
use skeg_lab::spectral::{Advection, Burgers, Heat, Spectrogram};

pub use skeg_lab_examples::load_dog;

/// `output/ch02/<name>`.
pub fn figure_path(name: &str) -> std::path::PathBuf {
    skeg_lab_examples::output_path("ch02", name)
}

/// Seeded RNG, so every run draws the same noise.
pub fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// `n` standard normal samples.
pub fn randn(n: usize, rng: &mut StdRng) -> Vec<f64> {
    (0..n)
        .map(|_| rng.sample::<f64, _>(StandardNormal))
        .collect()
}

/// A sampled periodic function: grid, samples, and period.
#[derive(Clone, Debug)]
pub struct Periodic {
    /// Sample points.
    pub x: Vec<f64>,
    /// Function values.
    pub f: Vec<f64>,
    /// Period.
    pub period: f64,
}

/// The hat function on `[−π, π)` from Section 2.1 (Fig. 2.3), on the notebook's grid.
pub fn hat_function() -> Periodic {
    let dx = 0.001;
    let l = PI;
    let x: Vec<f64> = arange(-1.0 + dx, 1.0 + dx, dx)
        .into_iter()
        .map(|s| l * s)
        .collect();
    let n = x.len();
    let q = n / 4;
    let mut f = vec![0.0; n];
    for i in 0..q {
        f[q + i] = 4.0 / n as f64 * (i + 1) as f64;
        f[2 * q + i] = 1.0 - 4.0 / n as f64 * i as f64;
    }
    Periodic {
        x,
        f,
        period: 2.0 * l,
    }
}

/// The square wave on `[0, L]` (spacing 0.01, one on the middle half) used to show
/// the Gibbs phenomenon: `L = 2π` in Fig. 2.6, `L = 10` in the notebook's movie.
pub fn square_wave(l: f64) -> Periodic {
    let dx = 0.01;
    let x = arange(0.0, l + dx, dx);
    let n = x.len();
    let q = n / 4;
    let f = (0..n)
        .map(|i| if (q..3 * q).contains(&i) { 1.0 } else { 0.0 })
        .collect();
    Periodic { x, f, period: l }
}

/// The two sampled functions of the inner-product illustration (Fig. 2.1): `(x, f, g)`
/// at 27 points `x = 0.1, 0.2, …, 2.7`, transcribed from the notebook.
pub fn inner_product_samples() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let f = vec![
        0.0, 0.0, 0.1, 0.2, 0.25, 0.2, 0.25, 0.3, 0.35, 0.43, 0.45, 0.5, 0.55, 0.5, 0.4, 0.425,
        0.45, 0.425, 0.4, 0.35, 0.3, 0.25, 0.225, 0.2, 0.1, 0.0, 0.0,
    ];
    let g = [
        0.0, 0.0, 0.025, 0.1, 0.2, 0.175, 0.2, 0.25, 0.25, 0.3, 0.32, 0.35, 0.375, 0.325, 0.3,
        0.275, 0.275, 0.25, 0.225, 0.225, 0.2, 0.175, 0.15, 0.15, 0.05, 0.0, 0.0,
    ]
    .iter()
    .map(|v| v - 0.025)
    .collect();
    let x = (1..=f.len()).map(|i| 0.1 * i as f64).collect();
    (x, f, g)
}

/// The fine grid the notebook evaluates its splines on: `arange(0.1, x_last, 0.01)`.
pub fn inner_product_fine_grid(x: &[f64]) -> Vec<f64> {
    arange(0.1, x[x.len() - 1], 0.01)
}

/// The denoising example's signal (Fig. 2.9): `sin(2π·50t) + sin(2π·120t)` on
/// `[0, 1)` sampled at 1 kHz. Returns `(t, clean)`.
pub fn two_tone() -> (Vec<f64>, Vec<f64>) {
    let t = arange(0.0, 1.0, 0.001);
    let f = t
        .iter()
        .map(|s| (2.0 * PI * 50.0 * s).sin() + (2.0 * PI * 120.0 * s).sin())
        .collect();
    (t, f)
}

/// The spectral derivative example (Fig. 2.11): `f(x) = cos(x) e^{−x²/25}` on 128
/// points of `[−15, 15)`. Returns `(x, f, exact f′, domain length)`.
pub fn gaussian_cosine() -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let (n, l) = (128, 30.0);
    let x = arange(-l / 2.0, l / 2.0, l / f64::from(n));
    let f: Vec<f64> = x.iter().map(|s| s.cos() * (-s * s / 25.0).exp()).collect();
    let df = x
        .iter()
        .zip(&f)
        .map(|(s, fs)| -(s.sin() * (-s * s / 25.0).exp() + 2.0 / 25.0 * s * fs))
        .collect();
    (x, f, df, l)
}

/// A PDE solution with states as columns (`n_x × n_t`).
#[derive(Clone, Debug)]
pub struct PdeSolution {
    /// Spatial grid.
    pub x: Vec<f64>,
    /// Output times.
    pub t: Vec<f64>,
    /// `u(x_i, t_j)` at `(i, j)`.
    pub u: Mat,
}

/// Heat equation, `α = 1` on `[−50, 50)` with 1000 points, a unit top hat on
/// `[−10, 10)`, out to `t = 9.9` (Fig. 2.13).
pub fn heat_solution() -> PdeSolution {
    let (alpha, l, n) = (1.0, 100.0, 1000);
    let dx = l / f64::from(n);
    let x = arange(-l / 2.0, l / 2.0, dx);
    let mut u0 = vec![0.0; x.len()];
    let (lo, hi) = (
        ((l / 2.0 - l / 10.0) / dx) as usize,
        ((l / 2.0 + l / 10.0) / dx) as usize,
    );
    u0[lo..hi].fill(1.0);
    let t = arange(0.0, 10.0, 0.1);
    let u = Heat::new(alpha, x.len(), l).solve(&u0, &t);
    PdeSolution { x, t, u }
}

/// One-way wave equation, `c = 2` on `[−10, 10)` with 1000 points, `u0 = sech x`,
/// 100 steps of 0.025 (Fig. 2.14).
pub fn wave_solution() -> PdeSolution {
    let (c, l, n, dt) = (2.0, 20.0, 1000, 0.025);
    let x = arange(-l / 2.0, l / 2.0, l / f64::from(n));
    let u0: Vec<f64> = x.iter().map(|s| 1.0 / s.cosh()).collect();
    let t = arange(0.0, 100.0 * dt, dt);
    let u = Advection::new(c, x.len(), l).solve(&u0, &t);
    PdeSolution { x, t, u }
}

/// Burgers' equation, `ν = 0.001` on `[−10, 10)` with 1000 points, `u0 = sech x`,
/// 100 outputs every 0.025 (Fig. 2.15), integrated with RK4 at `0.025 / substeps`.
pub fn burgers_solution(substeps: usize) -> PdeSolution {
    let (nu, l, n, dt) = (0.001, 20.0, 1000, 0.025);
    let x = arange(-l / 2.0, l / 2.0, l / f64::from(n));
    let u0: Vec<f64> = x.iter().map(|s| 1.0 / s.cosh()).collect();
    let t = arange(0.0, 100.0 * dt, dt);
    let sys = Burgers::new(nu, x.len(), l);
    let traj = rk4(&sys, &u0, dt / substeps as f64, (t.len() - 1) * substeps);
    let u = Mat::from_fn(x.len(), t.len(), |i, j| traj.x[j * substeps][i]);
    PdeSolution { x, t, u }
}

/// Quadratic chirp from 50 Hz toward 250 Hz over 2 s at 1 kHz (Fig. 2.17).
/// Returns `(sample rate, signal)`.
pub fn quadratic_chirp() -> (f64, Vec<f64>) {
    let dt = 0.001;
    let (f0, f1, t1) = (50.0, 250.0, 2.0);
    let x = arange(0.0, 2.0, dt)
        .into_iter()
        .map(|t: f64| (2.0 * PI * t * (f0 + (f1 - f0) * t * t / (3.0 * t1 * t1))).cos())
        .collect();
    (1.0 / dt, x)
}

/// The first 40 s of Beethoven's Fifth from `DATA/beethoven_40sec.mat`.
/// Returns `(sample rate, samples)`.
pub fn load_beethoven() -> anyhow::Result<(f64, Vec<f64>)> {
    let path = skeg_lab_examples::data_path("beethoven_40sec.mat");
    let mat = load_mat(&path).map_err(|e| {
        anyhow::anyhow!(
            "{}: {e} (run `git submodule update --init`)",
            path.display()
        )
    })?;
    let fs = mat.scalar("FS")?;
    let y = mat.array("y")?.data;
    Ok((fs, y))
}

/// The book's image noise: `200 · randn` cast to `uint8`, which wraps modulo 256
/// (so the noise is nearly uniform over 0–255), scaled to `[0, 1]` units.
pub fn book_image_noise(rows: usize, cols: usize, rng: &mut StdRng) -> Mat {
    Mat::from_fn(rows, cols, |_, _| {
        let z: f64 = rng.sample(StandardNormal);
        ((200.0 * z).trunc() as i64).rem_euclid(256) as f64 / 255.0
    })
}

/// A space-time field for display: rows are times with the last time on top, like
/// the notebooks' `imshow(flipud(u))`.
pub fn time_up(u: &Mat) -> Mat {
    let nt = u.ncols();
    Mat::from_fn(nt, u.nrows(), |i, j| u[(j, nt - 1 - i)])
}

/// A 2-D "waterfall": every `every`-th snapshot, offset upward by `offset` per line,
/// colored from early (dark) to late (light).
pub fn waterfall(sol: &PdeSolution, every: usize, offset: f64) -> LinePlot {
    let picks: Vec<usize> = (0..sol.t.len()).step_by(every).collect();
    let mut plot = LinePlot::new().x_label("x").y_label("u (offset by time)");
    for (n, &j) in picks.iter().enumerate() {
        let y: Vec<f64> = (0..sol.x.len())
            .map(|i| sol.u[(i, j)] + n as f64 * offset)
            .collect();
        let shade = n as f64 / picks.len().max(2).saturating_sub(1) as f64;
        plot = plot.series(
            Series::line(&sol.x, &y)
                .color(Colormap::Viridis.color(0.85 * shade))
                .width(1),
        );
    }
    plot
}

/// The book's two views of a PDE solution side by side: a waterfall of every 10th
/// snapshot and the full field as an image (time upward). Writes `output/ch02/<file>`.
pub fn save_pde_figure(
    sol: &PdeSolution,
    title: &str,
    offset: f64,
    file: &str,
) -> anyhow::Result<()> {
    let path = figure_path(file);
    Figure::new(1, 2)
        .title(title)
        .panel_size(620, 560)
        .panel(waterfall(sol, 10, offset).title(format!(
            "Every 10th snapshot, t = 0 to {:.2}",
            sol.t[sol.t.len() - 1]
        )))
        .panel(
            ImagePlot::new(time_up(&sol.u))
                .title("u(x, t): x across, t upward")
                .colormap(Colormap::Viridis)
                .stretch(),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}

/// A spectrogram in dB for display: frequency increasing upward, cropped to
/// `max_freq`, and clipped `range_db` below its peak so the noise floor stays dark.
pub fn spectrogram_image(s: &Spectrogram, max_freq: f64, range_db: f64) -> ImagePlot {
    let db = s.decibels();
    let rows = s.freqs.iter().take_while(|&&f| f <= max_freq).count();
    let img = Mat::from_fn(rows, db.ncols(), |i, j| db[(rows - 1 - i, j)]);
    let (_, peak) = min_max(img.as_ref()).unwrap_or((0.0, 0.0));
    ImagePlot::new(img)
        .colormap(Colormap::Viridis)
        .range(peak - range_db, peak)
        .stretch()
}

/// Every `k`-th row and column: shrinks large images for comparison against the
/// strided reference arrays.
pub fn strided(m: &Mat, k: usize) -> Mat {
    Mat::from_fn(m.nrows().div_ceil(k), m.ncols().div_ceil(k), |i, j| {
        m[(i * k, j * k)]
    })
}
