//! Section 7.2 (Fig. 7.3): exact DMD of the vorticity behind a circular cylinder
//! (`CH07_SEC02_DMD_Cylinder`, data `DATA/VORTALL.mat`: 151 snapshots of a
//! 199 × 449 grid, each flattened column-major into a column).
//!
//! DMD at rank 21 (as in the notebook) on `X = [x₁ … x₁₅₀]`, `X' = [x₂ … x₁₅₁]`:
//!
//! * the singular values of `X` come in pairs after the mean flow (the traveling
//!   vortex street is a sum of standing waves);
//! * the eigenvalues lie on the unit circle (periodic shedding), at multiples of the
//!   shedding frequency;
//! * the modes are the mean flow and its harmonics, and the rank-21 model reproduces
//!   every snapshot.
//!
//! The notebook plots the real part of its second mode, clipped to a symmetric range
//! set by the smaller of `|min|` and `|max|`, with contour lines; here modes are sorted
//! by frequency, the same clipping is used, and contours are left out.
//!
//! Run: `cargo run --release -p ch07-dynamics --bin dmd_cylinder`

use anyhow::Context;
use ch07_dynamics::figure_path;
use skeg_lab::Mat;
use skeg_lab::core::matlab::load_mat;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
use skeg_lab::sysid::{dmd, shift_pair};

const NY: usize = 199;
const NX: usize = 449;

fn main() -> anyhow::Result<()> {
    let path = skeg_lab_examples::data_path("VORTALL.mat");
    let vort = load_mat(&path)
        .with_context(|| format!("loading {} (book data submodule)", path.display()))?
        .matrix("VORTALL")?;
    println!("VORTALL: {} x {}", vort.nrows(), vort.ncols());
    let (x, xp) = shift_pair(vort.as_ref());
    let r = 21;
    let fit = dmd(x.as_ref(), xp.as_ref(), r)?;

    // Modes in order of frequency (one of each conjugate pair, plus the mean).
    let mut order: Vec<usize> = (0..r)
        .filter(|&j| fit.eigenvalues[j].im >= -1e-12)
        .collect();
    order.sort_by(|&a, &b| {
        fit.eigenvalues[a]
            .arg()
            .total_cmp(&fit.eigenvalues[b].arg())
    });
    println!(" mode   |λ|          arg λ      |b|");
    for &j in &order {
        let l = fit.eigenvalues[j];
        println!(
            " {j:>4}   {:.10}  {:9.6}  {:10.4e}",
            l.norm(),
            l.arg(),
            fit.amplitudes[j].norm()
        );
    }
    let pred = fit.predict(x.ncols());
    let err = (&pred - &x).norm_l2() / x.norm_l2();
    println!(
        "rank-{r} reconstruction of all {} snapshots: relative error {err:.3e}",
        x.ncols()
    );

    // Spectrum: singular values and eigenvalues on the unit circle.
    let s = &fit.singular_values;
    let idx: Vec<f64> = (1..=s.len()).map(|k| k as f64).collect();
    let theta: Vec<f64> = (0..=200)
        .map(|k| f64::from(k) * std::f64::consts::TAU / 200.0)
        .collect();
    let (cx, cy): (Vec<f64>, Vec<f64>) = theta.iter().map(|t| (t.cos(), t.sin())).unzip();
    let re: Vec<f64> = fit.eigenvalues.iter().map(|l| l.re).collect();
    let im: Vec<f64> = fit.eigenvalues.iter().map(|l| l.im).collect();
    let spectrum = figure_path("dmd_cylinder_spectrum.png");
    Figure::new(1, 2)
        .panel_size(560, 520)
        .panel(
            LinePlot::new()
                .title("Singular values of X")
                .x_label("k")
                .log_y(true)
                .series(Series::points(&idx, s).width(3))
                .series(
                    Series::points(&idx[..r], &s[..r])
                        .width(3)
                        .color(RGBColor(213, 94, 0))
                        .label(format!("rank {r}")),
                ),
        )
        .panel(
            LinePlot::new()
                .title("DMD eigenvalues")
                .x_label("Re λ")
                .y_label("Im λ")
                .x_range(-1.1, 1.1)
                .y_range(-1.1, 1.1)
                .series(
                    Series::line(&cx, &cy)
                        .color(RGBColor(150, 150, 150))
                        .dashed(),
                )
                .series(
                    Series::points(&re, &im)
                        .width(4)
                        .color(RGBColor(213, 94, 0)),
                ),
        )
        .save(&spectrum)?;
    println!("Wrote {}", spectrum.display());

    // Real parts of the first four modes, as 199 × 449 images.
    let modes = figure_path("dmd_cylinder_modes.png");
    let mut fig = Figure::new(2, 2).panel_size(700, 340);
    for (rank, &j) in order.iter().take(4).enumerate() {
        let field = Mat::from_fn(NY, NX, |row, col| fit.modes[(row + NY * col, j)].re);
        let (lo, hi) = skeg_lab::core::linalg::min_max(field.as_ref()).unwrap_or((-1.0, 1.0));
        let m = lo.abs().min(hi.abs());
        let label = if rank == 0 {
            "Mode 1 (mean flow)".to_string()
        } else {
            format!("Mode {} (harmonic {rank})", rank + 1)
        };
        fig = fig.panel(
            ImagePlot::new(field)
                .title(label)
                .colormap(Colormap::RdBu)
                .range(-m, m),
        );
    }
    fig.save(&modes)?;
    println!("Wrote {}", modes.display());
    Ok(())
}
