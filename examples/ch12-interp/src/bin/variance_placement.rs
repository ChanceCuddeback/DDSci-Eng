//! Section 12.4, gappy measurements at maximal variance (Codes 12.6–12.9,
//! Figs. 12.12–12.14; after Karniadakis and co-workers).
//!
//! * `fig12_12_extrema.png`: the modes, and the local maxima and minima of each mode
//!   (the candidate sensor locations), one row per mode.
//! * `fig12_13_random_extrema.png`: `log κ(M)` and `log(E + 1)` for 100 random draws
//!   of 20 sensors from the 55 extrema.
//! * `fig12_14_comparison.png`: (a) the maximum of each mode (10 sensors, Code 12.6),
//!   (b) maxima and minima (19 sensors, Code 12.7), (c) one random draw of 20 extrema,
//!   (d) the 5 draws of (c) with the smallest `κ`, and (e) the condition-number
//!   minimization of Sec. 12.3 with 20 sensors (red).
//!
//! As in the book, the 55 extrema count a grid point once per mode it is an
//! extremum of (there are 43 distinct points), and draws are without replacement from
//! those 55 entries (`randsample(length(ns), 20)`), so a draw can have fewer than 20
//! distinct sensors. The notebook draws with replacement (`np.random.choice`), uses all
//! 55 extrema for bar (c) instead of a random 20, and sorts the 100 errors and the 100
//! condition numbers separately for (d); here (d) takes the five draws with the
//! smallest `κ` and shows their own errors.
//!
//! The modes ψ1, ψ3, …, ψ9 are even functions, so their extrema away from x = 0 come
//! in mirror-image pairs at `±x`. Which of a pair `argmax` returns is decided by rounding,
//! and the FFT construction of the modes (Code 12.1) is only accurate to ~4·10⁻⁵, so
//! here entries within `10⁻⁴ · max|ψ_k|` of the extreme count as ties and the left one
//! is taken (MATLAB's first-index rule applied to the exact modes). For the maxima this
//! reproduces NumPy's choice (E = 4.735, κ = 3464 for (a)). For the minima NumPy
//! happens to pick the right-hand point for modes 7 and 9, which gives E = 1.68,
//! κ = 25.6 for (b) against E = 2.44, κ = 51.9 here: the same algorithm, a different
//! tie-break.

use ch12_interp::{
    GRAY, book_gappy, figure_path, hermite_modes, hot, index_axis, l2_error, randsample, rng,
    sensor_image, test_function,
};
use skeg_lab::Mat;
use skeg_lab::core::stats::trapezoid_weights;
use skeg_lab::interp::{Criterion, greedy_placement, local_extrema, mode_maxima, mode_minima};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, ImagePlot, LinePlot, Series};

/// Relative tolerance for ties between mirror-image extrema (see the module docs).
const RTOL: f64 = 1e-4;

fn main() -> anyhow::Result<()> {
    let (x, psi) = hermite_modes();
    let n = x.len();
    let k = psi.ncols();
    let f = test_function(&x);
    let fit_stats = |s: &[usize]| {
        let g = book_gappy(psi.as_ref(), &x, &f, s);
        (l2_error(&g.reconstruction, &f), g.condition)
    };

    // Code 12.6: maximum of each mode.
    let ns_max = mode_maxima(psi.as_ref(), RTOL);
    let (e_a, c_a) = fit_stats(&ns_max);
    // Code 12.7: plus the minimum of modes 2-10 (mode 1 has no interior minimum).
    let mut ns_mm = ns_max.clone();
    ns_mm.extend(&mode_minima(psi.as_ref(), RTOL)[1..]);
    let (e_b, c_b) = fit_stats(&ns_mm);
    println!(
        "(a) maxima, {} sensors: E = {e_a:.3}, κ = {c_a:.1}",
        ns_max.len()
    );
    println!(
        "(b) max + min, {} sensors: E = {e_b:.3}, κ = {c_b:.2}",
        ns_mm.len()
    );

    // Code 12.8: all interior extrema.
    let ext = local_extrema(psi.as_ref());
    let pool = ext.pooled();
    let mut distinct = pool.clone();
    distinct.sort_unstable();
    distinct.dedup();
    let (e_all, c_all) = fit_stats(&distinct);
    println!(
        "extrema: {} entries, {} distinct points; all of them: E = {e_all:.3}, κ = {c_all:.2}",
        pool.len(),
        distinct.len()
    );

    // Fig. 12.12: modes (ψ1 at the bottom) and the extrema of each mode.
    let modes_img = Mat::from_fn(k, n, |i, j| psi[(j, k - 1 - i)]);
    let per_mode: Vec<Vec<usize>> = (0..k).rev().map(|m| ext.of_mode(m)).collect();
    Figure::new(2, 1)
        .panel_size(900, 260)
        .panel(
            ImagePlot::new(modes_img)
                .colormap(hot())
                .stretch()
                .title("modes ψ1 (bottom) … ψ10 (top)"),
        )
        .panel(sensor_image(&per_mode, n).title("local maxima and minima of each mode"))
        .save(figure_path("fig12_12_extrema.png"))?;

    // Code 12.9: 100 random draws of 20 from the pool.
    let mut r = rng(5);
    let mut trials: Vec<(f64, f64)> = Vec::with_capacity(100);
    for _ in 0..100 {
        let s: Vec<usize> = randsample(pool.len(), 20, &mut r)
            .into_iter()
            .map(|i| pool[i])
            .collect();
        let mut s = s;
        s.sort_unstable();
        s.dedup();
        trials.push(fit_stats(&s));
    }
    let lc: Vec<f64> = trials.iter().map(|t| t.1.ln()).collect();
    let le: Vec<f64> = trials.iter().map(|t| (t.0 + 1.0).ln()).collect();
    Figure::new(2, 1)
        .panel_size(800, 300)
        .panel(
            LinePlot::new()
                .title("log κ(M), 100 draws of 20 extrema")
                .series(Series::bars(&index_axis(100), &lc).color(GRAY)),
        )
        .panel(
            LinePlot::new()
                .title("log(E+1)")
                .series(Series::bars(&index_axis(100), &le).color(GRAY)),
        )
        .save(figure_path("fig12_13_random_extrema.png"))?;

    // Fig. 12.14.
    let w = trapezoid_weights(&x);
    let g = greedy_placement(psi.as_ref(), 20, Some(&w), Criterion::MinCondition)?;
    let (e_w, c_w) = fit_stats(&g.sensors);
    let mut order: Vec<usize> = (0..100).collect();
    order.sort_by(|&a, &b| trials[a].1.total_cmp(&trials[b].1));
    let (e_c, c_c) = trials[0];
    println!("(c) one random draw: E = {e_c:.3}, κ = {c_c:.2}");
    for &j in &order[..5] {
        println!(
            "(d) draw {j:2}: E = {:.3}, κ = {:.2}",
            trials[j].0, trials[j].1
        );
    }
    println!("(e) min κ, 20 sensors: E = {e_w:.3}, κ = {c_w:.2}");
    // Bars: a, b, c, gap, gap, d×5, gap, gap, e (13 slots as in the notebook).
    let mut e_bars = vec![e_a, e_b, e_c, 0.0, 0.0];
    let mut c_bars = vec![c_a, c_b, c_c, 1.0, 1.0];
    for &j in &order[..5] {
        e_bars.push(trials[j].0);
        c_bars.push(trials[j].1);
    }
    e_bars.extend([0.0, 0.0]);
    c_bars.extend([1.0, 1.0]);
    let slots = index_axis(12);
    let le: Vec<f64> = e_bars.iter().map(|e| (e + 1.0).ln()).collect();
    let lc: Vec<f64> = c_bars.iter().map(|c| c.ln()).collect();
    let red = RGBColor(220, 0, 0);
    Figure::new(2, 1)
        .panel_size(800, 300)
        .panel(
            LinePlot::new()
                .title("log(E+1): (a) max, (b) max+min, (c) random 20, (d) best 5, (e) min κ")
                .series(Series::bars(&slots, &le).color(GRAY))
                .series(Series::bars(&[12.0], &[(e_w + 1.0).ln()]).color(red)),
        )
        .panel(
            LinePlot::new()
                .title("log κ(M)")
                .series(Series::bars(&slots, &lc).color(GRAY))
                .series(Series::bars(&[12.0], &[c_w.ln()]).color(red)),
        )
        .save(figure_path("fig12_14_comparison.png"))?;
    println!("wrote output/ch12/fig12_12..14_*.png");
    Ok(())
}
