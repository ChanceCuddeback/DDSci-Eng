//! Section 12.3, gappy measurements that minimize the condition number
//! (Code 12.5, Figs. 12.8–12.11; Willcox 2006).
//!
//! * `fig12_8_first_iterations.png`: `log κ(M)` for a sensor at each free point in
//!   the first four iterations; the chosen point in red, occupied points as gaps.
//! * `fig12_9_min_condition.png`: `log κ(M)` and `log(E + 1)` over 20 iterations and
//!   the sensors switching on (one row per iteration).
//! * `fig12_10_convergence.png`: reconstructions of `f` (Eq. 12.11) at iterations
//!   1–20 and 9–20 as waterfalls, with `f` itself drawn last (at "iteration 25").
//!   The left panel is clipped to `|f̃| ≤ 10`: before ten sensors the fits blow up.
//! * `fig12_11_proxy.png`: the cheaper proxy (sum of diagonal minus sum of
//!   off-diagonal entries of `M`, maximized) over 60 iterations.
//!
//! The book's text for the proxy prints the wrong two lines of code (it repeats
//! `nall=setdiff(nall,ns)` and `P=zeros(n,1); P(ns)=1;`); the notebook's change,
//! `con = 2*sum(diag(M2)) - sum(M2(:))` with `argmax`, is what is used here.
//!
//! Until ten sensors are placed `M` is singular and `κ(M)` is rounding noise
//! (`10¹⁶`–`10¹⁸`), so the first nine choices depend on the floating-point details of
//! the SVD. The book reports x23, x52, x37, x77 for the first four sensors; NumPy gives
//! x59, x42, x28, x72, and this implementation x23, x68, x76, x51 (on the machine it
//! was written on; SIMD paths in the SVD can change the noise). From
//! the tenth sensor on `κ` drops to `O(10)` and the comparison is meaningful. The proxy
//! does not suffer from this and reproduces the book's x37, x38, x36, x31 exactly.
//! Code 12.5 loops over `n − jsense` candidates, which skips the last free point;
//! `skeg_lab_interp::greedy_placement` tries them all.

use ch12_interp::{
    GRAY, book_gappy, figure_path, hermite_modes, index_axis, l2_error, sensor_image,
    test_function, waterfall,
};
use skeg_lab::Mat;
use skeg_lab::core::stats::trapezoid_weights;
use skeg_lab::interp::{Criterion, greedy_placement};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Series};

/// Reconstruction and error after each placement.
fn track(
    psi: skeg_lab::MatRef<'_>,
    x: &[f64],
    f: &[f64],
    sensors: &[usize],
) -> (Vec<Vec<f64>>, Vec<f64>) {
    (1..=sensors.len())
        .map(|k| {
            let fit = book_gappy(psi, x, f, &sensors[..k]);
            let e = l2_error(&fit.reconstruction, f);
            (fit.reconstruction, e)
        })
        .unzip()
}

fn one_based(s: &[usize]) -> String {
    s.iter()
        .map(|i| format!("x{}", i + 1))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Cumulative sensor sets, bottom row first as in `pcolor(-Psum')`: the last row
/// holds the first sensor, the first row all of them.
fn cumulative(s: &[usize]) -> Vec<Vec<usize>> {
    (1..=s.len()).rev().map(|k| s[..k].to_vec()).collect()
}

fn main() -> anyhow::Result<()> {
    let (x, psi) = hermite_modes();
    let n = x.len();
    let f = test_function(&x);
    let w = trapezoid_weights(&x);

    // Code 12.5: minimize κ(M), 20 sensors.
    let g = greedy_placement(psi.as_ref(), 20, Some(&w), Criterion::MinCondition)?;
    let (recon, err) = track(psi.as_ref(), &x, &f, &g.sensors);
    println!("min κ sensors: {}", one_based(&g.sensors));
    let log_k: Vec<f64> = g.scores.iter().map(|v| v.ln()).collect();
    println!(
        "log κ: {}",
        log_k
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("E after 10 / 20 sensors: {:.3} / {:.3}", err[9], err[19]);

    // Fig. 12.8: candidate curves of the first four iterations.
    // 1-based grid index, as in the book's x23, x52, ...
    let grid1: Vec<f64> = index_axis(n).iter().map(|i| i + 1.0).collect();
    let mut fig = Figure::new(4, 1).panel_size(900, 200);
    for k in 0..4 {
        let cand: Vec<f64> = g.candidates[k]
            .iter()
            .map(|v| if v.is_nan() { 0.0 } else { v.ln() })
            .collect();
        let mut chosen = vec![0.0; n];
        chosen[g.sensors[k]] = cand[g.sensors[k]];
        fig = fig.panel(
            LinePlot::new()
                .title(format!(
                    "iteration {}: log κ(M) with a sensor at x_k; chosen x{}",
                    k + 1,
                    g.sensors[k] + 1
                ))
                .x_range(0.0, 82.0)
                .series(Series::bars(&grid1, &cand).color(GRAY))
                .series(Series::bars(&grid1, &chosen).color(RGBColor(220, 0, 0))),
        );
    }
    fig.save(figure_path("fig12_8_first_iterations.png"))?;

    // Fig. 12.9.
    let log_e: Vec<f64> = err.iter().map(|e| (e + 1.0).ln()).collect();
    let it: Vec<f64> = (1..=20).map(f64::from).collect();
    Figure::new(3, 1)
        .panel_size(800, 260)
        .panel(
            LinePlot::new()
                .title("log κ(M) vs. number of sensors")
                .series(Series::bars(&it, &log_k).color(GRAY)),
        )
        .panel(
            LinePlot::new()
                .title("log(E+1)")
                .series(Series::bars(&it, &log_e).color(GRAY)),
        )
        .panel(
            sensor_image(&cumulative(&g.sensors), n)
                .title("sensors on (iteration 1 at the bottom, 20 at the top)"),
        )
        .save(figure_path("fig12_9_min_condition.png"))?;

    // Fig. 12.10: waterfalls of the reconstructions, f at "iteration 25".
    let clip = |v: f64| v.clamp(-10.0, 10.0);
    let t_all: Vec<f64> = it.iter().copied().chain([25.0]).collect();
    let z_all = Mat::from_fn(n, 21, |i, k| if k < 20 { clip(recon[k][i]) } else { f[i] });
    let t_late: Vec<f64> = (9..=20).map(f64::from).chain([25.0]).collect();
    let z_late = Mat::from_fn(n, 13, |i, k| if k < 12 { recon[k + 8][i] } else { f[i] });
    Figure::new(1, 2)
        .panel_size(600, 600)
        .panel(
            waterfall(&x, &t_all, z_all.as_ref(), 0.12, 1.0)
                .title("iterations 1–20 and f (clipped to ±10)"),
        )
        .panel(waterfall(&x, &t_late, z_late.as_ref(), 0.12, 0.35).title("iterations 9–20 and f"))
        .save(figure_path("fig12_10_convergence.png"))?;

    // Fig. 12.11: the proxy, 60 sensors.
    let p = greedy_placement(psi.as_ref(), 60, Some(&w), Criterion::MaxDiagonal)?;
    let (_, err2) = track(psi.as_ref(), &x, &f, &p.sensors);
    println!("proxy sensors (first 8): {}", one_based(&p.sensors[..8]));
    println!(
        "proxy E after 20 / 60 sensors: {:.3} / {:.3}",
        err2[19], err2[59]
    );
    let it60: Vec<f64> = (1..=60).map(f64::from).collect();
    let log_e2: Vec<f64> = err2.iter().map(|e| (e + 1.0).ln()).collect();
    Figure::new(3, 1)
        .panel_size(800, 260)
        .panel(
            LinePlot::new()
                .title("Σ diag(M) − Σ offdiag(M) vs. number of sensors")
                .series(Series::bars(&it60, &p.scores).color(GRAY)),
        )
        .panel(
            LinePlot::new()
                .title("log(E+1)")
                .series(Series::bars(&it60, &log_e2).color(GRAY)),
        )
        .panel(
            sensor_image(&cumulative(&p.sensors), n)
                .title("sensors on (iteration 1 at the bottom, 60 at the top)"),
        )
        .save(figure_path("fig12_11_proxy.png"))?;
    println!("wrote output/ch12/fig12_8..11_*.png");
    Ok(())
}
