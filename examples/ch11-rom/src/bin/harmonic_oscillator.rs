//! Section 11.2, Figs 11.2–11.3 (Codes 11.1–11.2): POD of the quantum harmonic
//! oscillator `i u_t + ½ u_xx − (x²/2) u = 0`.
//!
//! Gaussian initial data `exp(−0.2 (x − x0)²)` is evolved spectrally on `L = 30`,
//! `n = 512` and sampled at `t = 0:0.2:20` (101 snapshots). The symmetric pulse
//! (`x0 = 0`) excites only even Gauss–Hermite functions and its SVD has about five
//! significant modes, all symmetric; the offset pulse (`x0 = 1`) needs about twice as
//! many and also produces odd modes. The POD modes come out close to the
//! Gauss–Hermite functions (Eq. 11.26), the "ideal" basis, but ordered by energy
//! rather than eigenvalue (Fig. 11.3). For `x0 = 0` the overlaps with the
//! Gauss–Hermite functions are 0.98–1.00. For `x0 = 1` the second and third singular
//! values are nearly equal (15.6% and 14.6%), so modes 2 and 3 come out as mixtures of
//! `ψ₁` and `ψ₂` (overlaps 0.87 and 0.49). Mode 3 is mostly `ψ₁`, as the book says,
//! but it is not as clean as its Fig. 11.3 suggests.
//!
//! Differences from the book: `ode45` is replaced by integrating-factor RK4
//! (`skeg_lab_spectral::Schrodinger`, agreeing with tight-tolerance `odeint` to ~1e-8); the 3-D surfaces of Fig. 11.2 are
//! drawn as images of `|u(x, t)|`. The notebook (`CH11_SEC02_1`) uses
//! `t = np.arange(0, 20, .2)`, i.e. 100 snapshots without `t = 20`; this follows the
//! book's 101. POD modes of complex data are defined up to a phase: each is rotated
//! so its largest entry is real and positive before its real part is plotted
//! (the notebook plots the real part of whatever phase the SVD returns).
//!
//! Beyond the book: the POD-Galerkin ROM `ȧ = Ψ* L Ψ a` of the offset case, for a
//! few ranks, against the full simulation.
//!
//! Run: `cargo run -p ch11-rom --bin harmonic_oscillator`

use ch11_rom::{Simulation, column, figure_path, fix_phase, harmonic_oscillator};
use skeg_lab::Mat;
use skeg_lab::core::C64;
use skeg_lab::plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
use skeg_lab::rom::{GalerkinRom, Pod, gauss_hermite};
use skeg_lab_examples::timed;

/// `|u|` on `|x| ≤ 8`, x across and t upward.
fn field_image(sim: &Simulation) -> Mat {
    let cols: Vec<usize> = (0..sim.x.len())
        .filter(|&i| sim.x[i].abs() <= 8.0)
        .collect();
    let nt = sim.t.len();
    Mat::from_fn(nt, cols.len(), |i, j| sim.u[(cols[j], nt - 1 - i)].norm())
}

fn energy_panel(pod: &Pod<C64>, title: &str) -> LinePlot {
    let pct: Vec<f64> = pod.energy_percent().into_iter().take(25).collect();
    let idx: Vec<f64> = (1..=pct.len()).map(|k| k as f64).collect();
    LinePlot::new()
        .title(title)
        .x_label("mode")
        .y_label("100 sigma_k / sum sigma")
        .series(
            Series::points(&idx, &pct)
                .color(skeg_lab::plot::plotters::style::BLACK)
                .width(4),
        )
}

/// The first five modes on |x| ≤ 5, phase-fixed, real part.
fn modes_panel(x: &[f64], modes: &[Vec<f64>], title: &str, legend: bool) -> LinePlot {
    let keep: Vec<usize> = (0..x.len()).filter(|&i| x[i].abs() <= 5.0).collect();
    let xs: Vec<f64> = keep.iter().map(|&i| x[i]).collect();
    let mut p = LinePlot::new()
        .title(title)
        .x_label("x")
        .y_label("mode")
        .x_range(-5.0, 5.0);
    for (k, m) in modes.iter().enumerate() {
        let ys: Vec<f64> = keep.iter().map(|&i| m[i]).collect();
        let s = Series::line(&xs, &ys).width(2);
        p = p.series(if legend {
            s.label(format!("mode {}", k + 1))
        } else {
            s
        });
    }
    p
}

fn pod_modes(pod: &Pod<C64>, count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|k| {
            fix_phase(&column(&pod.modes, k))
                .iter()
                .map(|z| z.re)
                .collect()
        })
        .collect()
}

fn main() -> anyhow::Result<()> {
    let sym = timed("harmonic oscillator, x0 = 0", || harmonic_oscillator(0.0));
    let off = timed("harmonic oscillator, x0 = 1", || harmonic_oscillator(1.0));
    let pod_sym = Pod::new(sym.u.as_ref())?;
    let pod_off = Pod::new(off.u.as_ref())?;

    for (name, pod) in [("x0 = 0", &pod_sym), ("x0 = 1", &pod_off)] {
        let pct = pod.energy_percent();
        println!(
            "{name}: sigma energy % of the first 10 modes: {:?}",
            pct.iter()
                .take(10)
                .map(|p| (p * 100.0).round() / 100.0)
                .collect::<Vec<_>>()
        );
        println!(
            "  modes for 99.9% of the variance: {}; numerical rank (1e-10): {}",
            pod.rank_for_variance(0.999),
            pod.numerical_rank(1e-10)
        );
    }

    let path = figure_path("fig11_2_harmonic_oscillator.png");
    Figure::new(2, 2)
        .panel_size(620, 440)
        .panel(
            ImagePlot::new(field_image(&sym))
                .title("|u(x,t)|, x0 = 0 (x in [-8, 8] across, t up to 20)")
                .colormap(Colormap::Viridis)
                .stretch(),
        )
        .panel(
            ImagePlot::new(field_image(&off))
                .title("|u(x,t)|, x0 = 1")
                .colormap(Colormap::Viridis)
                .stretch(),
        )
        .panel(energy_panel(&pod_sym, "singular values, x0 = 0"))
        .panel(energy_panel(&pod_off, "singular values, x0 = 1"))
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Fig. 11.3: Gauss–Hermite functions vs the POD modes. Normalize the
    // Gauss–Hermite functions as vectors, like the POD modes.
    let x = &sym.x;
    let gh = gauss_hermite(5, x);
    let gh_modes: Vec<Vec<f64>> = (0..5)
        .map(|k| {
            let col: Vec<f64> = (0..x.len()).map(|i| gh[(i, k)]).collect();
            let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
            col.iter().map(|v| v / norm).collect()
        })
        .collect();
    for (name, pod) in [("x0 = 0", &pod_sym), ("x0 = 1", &pod_off)] {
        println!("{name}: |<POD mode j, Gauss-Hermite k>| (rows j = 1..5, cols k = 0..4)");
        for j in 0..5 {
            let row: Vec<String> = gh_modes
                .iter()
                .map(|g| {
                    let ip: C64 = (0..x.len()).map(|i| pod.modes[(i, j)].conj() * g[i]).sum();
                    format!("{:.3}", ip.norm())
                })
                .collect();
            println!("  {}", row.join("  "));
        }
    }
    let path = figure_path("fig11_3_harmonic_modes.png");
    Figure::new(3, 1)
        .panel_size(900, 330)
        .panel(modes_panel(
            x,
            &gh_modes,
            "Gauss-Hermite functions (11.26)",
            true,
        ))
        .panel(modes_panel(
            x,
            &pod_modes(&pod_sym, 5),
            "POD modes, x0 = 0",
            false,
        ))
        .panel(modes_panel(
            x,
            &pod_modes(&pod_off, 5),
            "POD modes, x0 = 1",
            false,
        ))
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Beyond the book: POD-Galerkin ROMs of the offset case.
    let u0 = column(&off.u, 0);
    for r in [5, 8, 10, 12, 15] {
        let basis = pod_off.basis(r);
        let rom = GalerkinRom::schrodinger(&off.eq, basis)?;
        let a0: Vec<C64> = (0..r)
            .map(|j| (0..u0.len()).map(|i| basis[(i, j)].conj() * u0[i]).sum())
            .collect();
        let a = rom.solve(&a0, &off.t, 0.01);
        let err = (pod_off.reconstruct(a.as_ref()) - &off.u).norm_l2() / off.u.norm_l2();
        let proj = (pod_off.approximate(r, off.u.as_ref()) - &off.u).norm_l2() / off.u.norm_l2();
        println!(
            "Galerkin ROM, x0 = 1, r = {r:2}: relative error {err:.2e} (best possible, projection: {proj:.2e})"
        );
    }
    Ok(())
}
