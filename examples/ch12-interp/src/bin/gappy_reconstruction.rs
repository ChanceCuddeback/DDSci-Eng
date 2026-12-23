//! Section 12.1, gappy POD (Codes 12.1–12.3, Figs. 12.1–12.3).
//!
//! The first ten Gauss–Hermite functions on `x ∈ [−4, 4]` (`Δx = 0.1`, 81 points)
//! are the basis. The test function `f` (Eq. 12.11) is reconstructed from all 81
//! points and from three random masks that measure each point with probability 0.2.
//!
//! * `fig12_1_modes_masks.png`: the modes as an image, and the three masks `P_j`.
//! * `fig12_2_reconstruction.png`: `f` (black), the full 10-mode projection (red) and
//!   the three gappy reconstructions; `log κ(M)` and the `ℓ²` error of each.
//! * `fig12_3_gappy_matrices.png`: `M` for full sampling (`≈ I`) and the three `M_j`,
//!   colour range `[−0.1, 0.3]` as in Code 12.3.
//!
//! The inner products are trapezoidal sums (`trapz(x, P.*ψ_j.*ψ_k)`), as in the book.
//! The masks come from a seeded RNG, so the numbers differ from the book's. The
//! notebook plots `log κ + 1` with the full-measurement bar fixed at `κ = 1`; here the
//! bars are `log κ(M)`, using the actual `κ(M) ≈ 1.32` for full sampling (`M` is not
//! exactly `I` because the modes are truncated to `[−4, 4]`).

use ch12_interp::{
    GRAY, book_gappy, figure_path, hermite_modes, hot, index_axis, l2_error, random_mask, rng,
    test_function,
};
use skeg_lab::Mat;
use skeg_lab::core::stats::trapezoid_weights;
use skeg_lab::interp::{gappy_matrix, mask_to_indices};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, ImagePlot, LinePlot, Series};

/// Default RNG seed for the three masks (override with the first argument).
const SEED: u64 = 3;

fn main() -> anyhow::Result<()> {
    let (x, psi) = hermite_modes();
    let n = x.len();
    let f = test_function(&x);
    let w = trapezoid_weights(&x);

    // Code 12.2: full projection a_j = trapz(x, f ψ_j).
    let all: Vec<usize> = (0..n).collect();
    let full = book_gappy(psi.as_ref(), &x, &f, &all);
    let m_full = gappy_matrix(psi.as_ref(), &all, Some(&w))?;
    println!(
        "full sampling: κ(M) = {:.4}, ‖f − Ψa‖ = {:.4}",
        full.condition,
        l2_error(&full.reconstruction, &f)
    );

    // Code 12.3: three random 20% masks.
    let seed = std::env::args().nth(1).map_or(Ok(SEED), |s| s.parse())?;
    let mut r = rng(seed);
    let masks: Vec<Vec<bool>> = (0..3).map(|_| random_mask(n, 0.2, &mut r)).collect();
    let mut fits = Vec::new();
    let mut ms = vec![m_full];
    for (j, mask) in masks.iter().enumerate() {
        let s = mask_to_indices(mask);
        let fit = book_gappy(psi.as_ref(), &x, &f, &s);
        println!(
            "mask P{}: {} points, κ(M) = {:.3}, ‖f − Ψã‖ = {:.4}",
            j + 1,
            s.len(),
            fit.condition,
            l2_error(&fit.reconstruction, &f)
        );
        ms.push(gappy_matrix(psi.as_ref(), &s, Some(&w))?);
        fits.push(fit);
    }

    // Fig. 12.1: modes, one row per mode with ψ1 at the bottom as in
    // pcolor(flipud(yharm(:,10:-1:1).')), and the masks.
    let k = psi.ncols();
    let modes_img = Mat::from_fn(k, n, |i, j| psi[(j, k - 1 - i)]);
    let mut fig = Figure::new(4, 1).panel_size(900, 220).panel(
        ImagePlot::new(modes_img)
            .colormap(hot())
            .stretch()
            .title("Gauss–Hermite modes ψ1 (bottom) … ψ10 (top), x ∈ [−4, 4]"),
    );
    for (j, mask) in masks.iter().enumerate() {
        let p: Vec<f64> = mask.iter().map(|&b| f64::from(u8::from(b))).collect();
        fig = fig.panel(
            LinePlot::new()
                .title(format!("P{}", j + 1))
                .x_range(-4.2, 4.2)
                .y_range(0.0, 1.0)
                .series(Series::bars(&x, &p).color(RGBColor(0, 0, 0))),
        );
    }
    fig.save(figure_path("fig12_1_modes_masks.png"))?;

    // Fig. 12.2: reconstructions, log κ, error.
    let colors = [
        RGBColor(0, 160, 0),
        RGBColor(200, 0, 200),
        RGBColor(0, 0, 230),
    ];
    let mut recon = LinePlot::new()
        .title("f (black), full (red), gappy P1–P3")
        .x_label("x")
        .series(Series::line(&x, &f).color(RGBColor(0, 0, 0)).label("f"))
        .series(
            Series::line(&x, &full.reconstruction)
                .color(RGBColor(220, 0, 0))
                .label("full"),
        );
    for (j, fit) in fits.iter().enumerate() {
        recon = recon.series(
            Series::line(&x, &fit.reconstruction)
                .color(colors[j])
                .label(format!("P{}", j + 1)),
        );
    }
    let conds: Vec<f64> = std::iter::once(full.condition)
        .chain(fits.iter().map(|g| g.condition))
        .map(f64::ln)
        .collect();
    let errs: Vec<f64> = std::iter::once(&full)
        .chain(&fits)
        .map(|g| l2_error(&g.reconstruction, &f))
        .collect();
    Figure::new(3, 1)
        .panel_size(900, 300)
        .panel(recon)
        .panel(
            LinePlot::new()
                .title("log κ(M): full, P1, P2, P3")
                .series(Series::bars(&index_axis(4), &conds).color(GRAY)),
        )
        .panel(
            LinePlot::new()
                .title("‖f − f̃‖₂: full, P1, P2, P3")
                .series(Series::bars(&index_axis(4), &errs).color(GRAY)),
        )
        .save(figure_path("fig12_2_reconstruction.png"))?;

    // Fig. 12.3: the gappy matrices, pcolor(10:-1:1, 1:10, M') with caxis([-0.1 0.3]).
    let titles = ["M (full)", "M1", "M2", "M3"];
    let mut fig = Figure::new(2, 2).panel_size(360, 360);
    for (m, t) in ms.iter().zip(titles) {
        let k = m.nrows();
        // pcolor(10:-1:1, 1:10, M') puts M(j,j) at x = 11 − j, y = j: the diagonal runs
        // from top left to bottom right.
        let img = Mat::from_fn(k, k, |i, j| m[(k - 1 - j, k - 1 - i)]);
        fig = fig.panel(
            ImagePlot::new(img)
                .colormap(hot())
                .range(-0.1, 0.3)
                .title(t),
        );
    }
    fig.save(figure_path("fig12_3_gappy_matrices.png"))?;
    println!("wrote output/ch12/fig12_1..3_*.png");
    Ok(())
}
