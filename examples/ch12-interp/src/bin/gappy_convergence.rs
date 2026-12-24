//! Section 12.2, error and convergence of gappy POD (Code 12.4, Figs. 12.4–12.7).
//!
//! * `fig12_4_convergence.png`: mean of `log(E + 1)` and `log κ(M)` over 1000
//!   random draws of 8, 16, 24, 32 and 40 sensors (10%–50% of the 81 points), plus
//!   full sampling; red bars span mean ± variance, as in the book.
//! * `fig12_5_statistics.png`: 200 draws of 20 sensors: `log κ` per draw and
//!   histograms of `log(E + 1)` and `log κ`.
//! * `fig12_6_masks.png`: the 200 masks, one per row, sensors in black.
//! * `fig12_7_best_worst.png`: the 10 best and 10 worst masks by `κ(M)`, and their
//!   condition numbers.
//!
//! Sensors are drawn without replacement, like MATLAB's `randsample(n, k)` in the
//! book. The notebook uses `np.random.choice(n, size=k)`, which samples *with*
//! replacement, so its "10%" draws have fewer than 8 distinct sensors on average and
//! its statistics are worse. The notebook also appends `Cfull` rather than
//! `log(Cfull)` to the condition-number bars (the book's Code 12.4 takes the log).
//! Fig. 12.7's bottom panel shows `log κ` here; the notebook multiplies the ten best
//! `κ` by 100 so they are visible on a linear axis.

use ch12_interp::{
    GRAY, bars_with_errors, book_gappy, figure_path, hermite_modes, histogram_bars, index_axis,
    l2_error, mean_var, randsample, rng, sensor_image, test_function,
};
use skeg_lab::plot::{Figure, LinePlot, Series};

fn main() -> anyhow::Result<()> {
    let (x, psi) = hermite_modes();
    let n = x.len();
    let f = test_function(&x);
    let all: Vec<usize> = (0..n).collect();
    let full = book_gappy(psi.as_ref(), &x, &f, &all);
    let e_full = l2_error(&full.reconstruction, &f);
    let mut r = rng(4);

    // Code 12.4: 1000 trials at each sampling level.
    let trials = 1000;
    let (mut e_mean, mut e_var, mut c_mean, mut c_var) = (vec![], vec![], vec![], vec![]);
    for level in 1..=5 {
        let k = 8 * level;
        let (mut le, mut lc) = (Vec::with_capacity(trials), Vec::with_capacity(trials));
        for _ in 0..trials {
            let s = randsample(n, k, &mut r);
            let fit = book_gappy(psi.as_ref(), &x, &f, &s);
            le.push((l2_error(&fit.reconstruction, &f) + 1.0).ln());
            lc.push(fit.condition.ln());
        }
        let (em, ev) = mean_var(&le);
        let (cm, cv) = mean_var(&lc);
        println!(
            "{k:2} sensors ({:2}%): log(E+1) = {em:.3} ± {ev:.3}, log κ = {cm:.2} ± {cv:.2}",
            10 * level
        );
        e_mean.push(em);
        e_var.push(ev);
        c_mean.push(cm);
        c_var.push(cv);
    }
    e_mean.push((e_full + 1.0).ln());
    e_var.push(0.0);
    c_mean.push(full.condition.ln());
    c_var.push(0.0);
    println!(
        "full: log(E+1) = {:.3}, log κ = {:.3}",
        e_mean[5], c_mean[5]
    );
    let lab = index_axis(6);
    Figure::new(2, 1)
        .panel_size(800, 320)
        .panel(
            bars_with_errors(&lab, &e_mean, &e_var)
                .title("log(E+1): 10%, 20%, 30%, 40%, 50%, 100%"),
        )
        .panel(
            bars_with_errors(&lab, &c_mean, &c_var)
                .title("log κ(M): 10%, 20%, 30%, 40%, 50%, 100%"),
        )
        .save(figure_path("fig12_4_convergence.png"))?;

    // 200 trials with 20 sensors (Figs. 12.5–12.7).
    let mut masks = Vec::with_capacity(200);
    let (mut le, mut lc) = (vec![], vec![]);
    for _ in 0..200 {
        let mut s = randsample(n, 20, &mut r);
        s.sort_unstable();
        let fit = book_gappy(psi.as_ref(), &x, &f, &s);
        le.push((l2_error(&fit.reconstruction, &f) + 1.0).ln());
        lc.push(fit.condition.ln());
        masks.push(s);
    }
    let (eh, ec) = histogram_bars(&le, 50);
    let (ch, cc) = histogram_bars(&lc, 50);
    Figure::new(3, 1)
        .panel_size(800, 280)
        .panel(
            LinePlot::new()
                .title("log κ(M) for 200 draws of 20 sensors")
                .x_label("trial")
                .series(Series::bars(&index_axis(200), &lc).color(GRAY)),
        )
        .panel(
            LinePlot::new()
                .title("histogram of log(E+1)")
                .series(Series::bars(&eh, &ec).color(GRAY)),
        )
        .panel(
            LinePlot::new()
                .title("histogram of log κ(M)")
                .series(Series::bars(&ch, &cc).color(GRAY)),
        )
        .save(figure_path("fig12_5_statistics.png"))?;

    // Fig. 12.6: sensors black on white (the book plots -P with a gray map).
    Figure::new(1, 1)
        .panel_size(500, 900)
        .panel(sensor_image(&masks, n).title("200 random 20-sensor masks (rows) over x ∈ [−4, 4]"))
        .save(figure_path("fig12_6_masks.png"))?;

    // Fig. 12.7: ten best and ten worst by κ.
    let mut order: Vec<usize> = (0..200).collect();
    order.sort_by(|&a, &b| lc[a].total_cmp(&lc[b]));
    let best: Vec<Vec<usize>> = order[..10].iter().map(|&j| masks[j].clone()).collect();
    let worst: Vec<Vec<usize>> = order[190..].iter().map(|&j| masks[j].clone()).collect();
    let mut bars: Vec<f64> = order[..10].iter().map(|&j| lc[j]).collect();
    bars.extend([0.0; 10]);
    bars.extend(order[190..].iter().map(|&j| lc[j]));
    println!(
        "20 sensors: best κ = {:.1}, worst κ = {:.3e}",
        lc[order[0]].exp(),
        lc[order[199]].exp()
    );
    Figure::new(3, 1)
        .panel_size(800, 220)
        .panel(sensor_image(&best, n).title("10 best masks (smallest κ)"))
        .panel(sensor_image(&worst, n).title("10 worst masks (largest κ)"))
        .panel(
            LinePlot::new()
                .title("log κ(M): 10 best, gap, 10 worst")
                .series(Series::bars(&index_axis(30), &bars).color(GRAY)),
        )
        .save(figure_path("fig12_7_best_worst.png"))?;
    println!("wrote output/ch12/fig12_4..7_*.png");
    Ok(())
}
