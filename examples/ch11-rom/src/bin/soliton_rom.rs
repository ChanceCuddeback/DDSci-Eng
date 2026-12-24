//! Section 11.3, Figs 11.4–11.5 (Codes 11.3–11.4): POD of NLS solitons and their
//! POD-Galerkin reduced-order models (Eqs. 11.32–11.45).
//!
//! `i u_t + ½ u_xx + |u|² u = 0` from `u(x, 0) = N sech(x)` on `L = 40`, `n = 512`,
//! sampled 21 times on `[0, 2π]`. The `N = 1` soliton only rotates its phase and is a
//! single POD mode; the `N = 2` breather oscillates and is dominated by two modes
//! (96.4% of `Σσ`; the book says 95-96%). About 60 and 200 Fourier modes exceed 1e-3 of
//! the peak spectrum, the book's "approximately 50 and 200".
//! Projecting the NLS onto the leading `r` modes gives an `r`-dimensional ODE
//! (`skeg_lab_rom::GalerkinRom`): `r = 1` reproduces the closed form of Eq. 11.36 and
//! `r = 2` the system of Eq. 11.43. The ROMs are compared with the full simulation at
//! 101 times, five times denser than the snapshots used to build them.
//!
//! Differences from the book: `ode45` is replaced by integrating-factor RK4; the
//! 3-D waterfalls are drawn as 2-D waterfalls offset by time. The book's
//! hand-derived Eqs. 11.43–11.45 assume real modes (`|ψ₁|²ψ₂²` and normalization by
//! `⟨ψ_j, ψ_j⟩`), but the POD modes of the complex NLS data are complex; the ROM here
//! uses the general projection `ȧ = Ψ* L Ψ a + i Ψ*(|Ψa|²Ψa)`, with the cubic term
//! precomputed as a tensor. The notebook (`CH11_SEC03_1`) stops at the POD and has no
//! ROM. The book attributes the `N = 2` phase drift partly to trapezoidal inner
//! products; the printout below also compares Simpson-weighted POD modes
//! (Section 11.4).
//!
//! Run: `cargo run -p ch11-rom --bin soliton_rom`

use std::f64::consts::PI;

use ch11_rom::{
    Simulation, column, figure_path, fix_phase, rom_prediction, soliton, soliton_times, waterfall,
};
use skeg_lab::Mat;
use skeg_lab::core::C64;
use skeg_lab::core::grid::linspace;
use skeg_lab::plot::plotters::style::{BLACK, BLUE, GREEN, RED, RGBColor};
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::rom::{Pod, simpson_weights};
use skeg_lab::spectral::{CMat, fftshift};
use skeg_lab_examples::timed;

/// `|û(k, t)|`, fftshifted, as columns, and the shifted wavenumbers.
fn spectrum(sim: &Simulation) -> (Vec<f64>, Mat) {
    let k = fftshift(sim.eq.grid().kappa());
    let cols: Vec<Vec<f64>> = (0..sim.t.len())
        .map(|j| {
            let mut c = column(&sim.u, j);
            sim.eq.grid().fft_complex_in_place(&mut c);
            fftshift(&c).iter().map(|z| z.norm()).collect()
        })
        .collect();
    let m = Mat::from_fn(k.len(), cols.len(), |i, j| cols[j][i]);
    (k, m)
}

fn energy_panel(pod: &Pod<C64>, title: &str) -> LinePlot {
    let pct = pod.energy_percent();
    let idx: Vec<f64> = (1..=pct.len()).map(|k| k as f64).collect();
    let mut p = LinePlot::new()
        .title(title)
        .x_label("mode")
        .y_label("100 sigma_k / sum sigma")
        .log_y(true)
        .series(Series::points(&idx, &pct).color(BLACK).width(4));
    for (k, color) in [BLUE, GREEN, RED].into_iter().enumerate() {
        p = p.series(
            Series::points(&idx[k..=k], &pct[k..=k])
                .color(color)
                .width(6),
        );
    }
    p
}

fn modes_panel(x: &[f64], pod: &Pod<C64>, title: &str) -> LinePlot {
    let keep: Vec<usize> = (0..x.len()).filter(|&i| x[i].abs() <= 10.0).collect();
    let xs: Vec<f64> = keep.iter().map(|&i| x[i]).collect();
    let mut p = LinePlot::new().title(title).x_label("x").y_label("Re mode");
    for (k, color) in [BLUE, GREEN, RED].into_iter().enumerate() {
        let m = fix_phase(&column(&pod.modes, k));
        let ys: Vec<f64> = keep.iter().map(|&i| m[i].re).collect();
        p = p.series(
            Series::line(&xs, &ys)
                .color(color)
                .width(2)
                .label(format!("mode {}", k + 1)),
        );
    }
    p
}

/// Relative 2-norm error of each column.
fn error_vs_time(approx: &CMat, truth: &CMat) -> Vec<f64> {
    (0..truth.ncols())
        .map(|j| {
            let d: f64 = (0..truth.nrows())
                .map(|i| (approx[(i, j)] - truth[(i, j)]).norm_sqr())
                .sum();
            let n: f64 = (0..truth.nrows()).map(|i| truth[(i, j)].norm_sqr()).sum();
            (d / n).sqrt()
        })
        .collect()
}

fn main() -> anyhow::Result<()> {
    let t = soliton_times();
    let s1 = timed("NLS, N = 1", || soliton(1.0, &t));
    let s2 = timed("NLS, N = 2", || soliton(2.0, &t));
    let x = s1.x.clone();

    // Fig. 11.4: evolution in x and in Fourier space.
    let (k, spec1) = spectrum(&s1);
    let (_, spec2) = spectrum(&s2);
    for (name, spec) in [("N = 1", &spec1), ("N = 2", &spec2)] {
        let peak = skeg_lab::core::linalg::max_abs(spec.as_ref());
        let active = |tol: f64| {
            (0..spec.nrows())
                .filter(|&i| (0..spec.ncols()).any(|j| spec[(i, j)] > tol * peak))
                .count()
        };
        println!(
            "{name}: Fourier modes above 1e-3 / 1e-6 of the peak at some time: {} / {}",
            active(1e-3),
            active(1e-6)
        );
    }
    let path = figure_path("fig11_4_soliton_evolution.png");
    Figure::new(2, 2)
        .panel_size(620, 460)
        .panel(
            waterfall(&x, &t, &s1.magnitude(), 0.4)
                .title("(a) |u|, N = 1")
                .x_label("x")
                .x_range(-10.0, 10.0),
        )
        .panel(
            waterfall(&x, &t, &s2.magnitude(), 0.4)
                .title("(b) |u|, N = 2")
                .x_label("x")
                .x_range(-10.0, 10.0),
        )
        .panel(
            waterfall(&k, &t, &spec1, 12.0)
                .title("(c) |u^(k)|, N = 1")
                .x_label("k")
                .x_range(-25.0, 25.0),
        )
        .panel(
            waterfall(&k, &t, &spec2, 30.0)
                .title("(d) |u^(k)|, N = 2")
                .x_label("k")
                .x_range(-25.0, 25.0),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Fig. 11.5: singular values and modes.
    let pod1 = Pod::new(s1.u.as_ref())?;
    let pod2 = Pod::new(s2.u.as_ref())?;
    for (name, pod) in [("N = 1", &pod1), ("N = 2", &pod2)] {
        let pct = pod.energy_percent();
        let var = pod.cumulative_variance();
        println!(
            "{name}: sigma % = {:.3}, {:.3}, {:.3}; first two modes hold {:.1}% of sum sigma, {:.2}% of the variance",
            pct[0],
            pct[1],
            pct[2],
            pct[0] + pct[1],
            100.0 * var[1]
        );
    }
    let path = figure_path("fig11_5_soliton_pod.png");
    Figure::new(2, 2)
        .panel_size(620, 440)
        .panel(energy_panel(&pod1, "(a) singular values, N = 1"))
        .panel(energy_panel(&pod2, "(b) singular values, N = 2"))
        .panel(modes_panel(&x, &pod1, "(c) POD modes, N = 1"))
        .panel(modes_panel(&x, &pod2, "(d) POD modes, N = 2"))
        .save(&path)?;
    println!("Wrote {}", path.display());

    // The one-mode reduction in the book's notation (Eqs. 11.34-11.36).
    let psi = fix_phase(&column(&pod1.modes, 0));
    let psi_xx = s1.eq.second_derivative(&psi);
    let alpha: C64 = psi_xx.iter().zip(&psi).map(|(d, p)| d * p.conj()).sum();
    let beta: C64 = psi.iter().map(|p| p * p.norm_sqr() * p.conj()).sum();
    let a0: C64 = column(&s1.u, 0)
        .iter()
        .zip(&psi)
        .map(|(u, p)| u * p.conj())
        .sum();
    println!(
        "N = 1, one mode: alpha = {:.5}, beta = {:.5}, |a(0)| = {:.5}: phase rate alpha/2 + beta|a0|^2 = {:.6} (exact soliton: 0.5)",
        alpha.re,
        beta.re,
        a0.norm(),
        0.5 * alpha.re + beta.re * a0.norm_sqr()
    );

    // ROMs against a denser full simulation.
    let tf = linspace(0.0, 2.0 * PI, 101);
    let f1 = timed("NLS N = 1 at 101 times", || soliton(1.0, &tf));
    let f2 = timed("NLS N = 2 at 101 times", || soliton(2.0, &tf));
    let mut perr = LinePlot::new()
        .title("(c) ROM relative error vs time")
        .x_label("t")
        .y_label("||u_ROM - u|| / ||u||")
        .log_y(true);
    let e1 = error_vs_time(&rom_prediction(&s1, &pod1, 1, &tf)?, &f1.u);
    println!(
        "N = 1, r = 1: max relative error {:.2e}",
        e1.iter().copied().fold(0.0, f64::max)
    );
    perr = perr.series(
        Series::line(&tf, &e1)
            .color(BLACK)
            .dashed()
            .label("N = 1, r = 1"),
    );
    let colors = [RGBColor(213, 94, 0), BLUE, GREEN, RED];
    let mut rom2 = None;
    let mut rom3 = None;
    for (r, color) in (1..=4).zip(colors) {
        let pred = rom_prediction(&s2, &pod2, r, &tf)?;
        let e = error_vs_time(&pred, &f2.u);
        println!(
            "N = 2, r = {r}: max relative error {:.2e}, at t = 2pi {:.2e}",
            e.iter().copied().fold(0.0, f64::max),
            e[e.len() - 1]
        );
        perr = perr.series(
            Series::line(&tf, &e)
                .color(color)
                .label(format!("N = 2, r = {r}")),
        );
        if r == 2 {
            rom2 = Some(pred);
        } else if r == 3 {
            rom3 = Some(pred);
        }
    }
    let (rom2, rom3) = (rom2.expect("r = 2 ran"), rom3.expect("r = 3 ran"));

    // Section 11.4: Simpson-weighted POD (21 snapshots, an odd count).
    let dt = t[1] - t[0];
    let pod2s = Pod::weighted(s2.u.as_ref(), &simpson_weights(t.len(), dt)?)?;
    for r in [2, 3] {
        let plain = error_vs_time(&rom_prediction(&s2, &pod2, r, &tf)?, &f2.u);
        let simpson = error_vs_time(&rom_prediction(&s2, &pod2s, r, &tf)?, &f2.u);
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        println!(
            "N = 2, r = {r}: mean relative error with plain POD {:.3e}, Simpson-weighted POD {:.3e}",
            mean(&plain),
            mean(&simpson)
        );
    }

    // Peak amplitude |u(0, t)|.
    let i0 = x
        .iter()
        .position(|&v| v.abs() < 1e-12)
        .expect("x = 0 is a grid point");
    let peak = |u: &CMat| -> Vec<f64> { (0..u.ncols()).map(|j| u[(i0, j)].norm()).collect() };
    let pamp = LinePlot::new()
        .title("(d) N = 2: |u(0, t)|")
        .x_label("t")
        .y_label("|u(0,t)|")
        .series(
            Series::line(&tf, &peak(&f2.u))
                .color(BLACK)
                .width(2)
                .label("full"),
        )
        .series(
            Series::line(&tf, &peak(&rom2))
                .color(BLUE)
                .dashed()
                .label("ROM r = 2"),
        )
        .series(
            Series::line(&tf, &peak(&rom3))
                .color(RED)
                .dashed()
                .label("ROM r = 3"),
        );
    let every5: Vec<usize> = (0..tf.len()).step_by(5).collect();
    let t5: Vec<f64> = every5.iter().map(|&j| tf[j]).collect();
    let pick = |u: &CMat| Mat::from_fn(u.nrows(), every5.len(), |i, j| u[(i, every5[j])].norm());
    let path = figure_path("soliton_rom.png");
    Figure::new(2, 2)
        .panel_size(620, 460)
        .panel(
            waterfall(&x, &t5, &pick(&f2.u), 0.4)
                .title("(a) full simulation, N = 2")
                .x_label("x")
                .x_range(-10.0, 10.0),
        )
        .panel(
            waterfall(&x, &t5, &pick(&rom2), 0.4)
                .title("(b) POD-Galerkin ROM, r = 2")
                .x_label("x")
                .x_range(-10.0, 10.0),
        )
        .panel(perr)
        .panel(pamp)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
