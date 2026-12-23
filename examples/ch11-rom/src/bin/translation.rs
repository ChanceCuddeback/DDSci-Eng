//! Section 11.5, Figs 11.7–11.8 (Code 11.5): POD of a translating wave, and
//! factoring the translation out.
//!
//! `u(x, t) = exp(−(x + 15 − 3t)²)` on `x = linspace(−20, 20, 200)`,
//! `t = linspace(0, 10, 41)`. The pulse never changes shape, yet its singular values
//! decay slowly (Fig. 11.7) and its POD modes look like Fourier modes over the swept
//! region (Fig. 11.8): POD has no notion of translation. The first modes each hold
//! about 8% of the variance `σ²`, as the book says (5.7% of `Σσ`, the quantity plotted).
//!
//! Beyond the book, which only describes the remedy (Eq. 11.72): estimate the
//! position `c(t)` by the center of mass, shift each snapshot back with a spectral
//! shift (`skeg_lab_rom::align_translation`), and the aligned data is rank one.
//!
//! Differences from the book: Fig. 11.7(a) is a 2-D waterfall rather than a 3-D
//! surface. The notebook (`CH11_SEC05_1_Invariance`) computes the SVD but does not
//! plot Fig. 11.8.
//!
//! Run: `cargo run -p ch11-rom --bin translation`

use ch11_rom::{figure_path, translating_wave, waterfall};
use skeg_lab::Mat;
use skeg_lab::plot::plotters::style::{BLACK, BLUE, RED};
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::rom::{Pod, align_translation};

fn energy_points(pod: &Pod<f64>, log: bool, title: &str) -> LinePlot {
    let pct = pod.energy_percent();
    let idx: Vec<f64> = (1..=pct.len()).map(|k| k as f64).collect();
    LinePlot::new()
        .title(title)
        .x_label("mode")
        .y_label("100 sigma_k / sum sigma")
        .log_y(log)
        .series(Series::points(&idx, &pct).color(BLACK).width(4))
}

fn columns_panel(x: &[f64], m: &Mat, count: usize, title: &str, xl: &str) -> LinePlot {
    let mut p = LinePlot::new().title(title).x_label(xl);
    for k in 0..count {
        let y: Vec<f64> = (0..m.nrows()).map(|i| m[(i, k)]).collect();
        p = p.series(
            Series::line(x, &y)
                .width(2)
                .label(format!("mode {}", k + 1)),
        );
    }
    p
}

fn main() -> anyhow::Result<()> {
    let (x, t, data) = translating_wave();
    let pod = Pod::new(data.as_ref())?;
    let pct = pod.energy_percent();
    println!(
        "translating wave: sigma % of the first 6 modes {:?}",
        pct.iter()
            .take(6)
            .map(|p| (p * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    );
    let var: Vec<f64> = pod.s.iter().map(|s| s * s).collect();
    let total: f64 = var.iter().sum();
    println!(
        "  share of the variance sigma_k^2 of the first 4 modes: {:?}",
        var.iter()
            .take(4)
            .map(|v| (1e4 * v / total).round() / 100.0)
            .collect::<Vec<_>>()
    );
    println!(
        "  modes for 99% / 99.99% of the variance: {} / {}",
        pod.rank_for_variance(0.99),
        pod.rank_for_variance(0.9999)
    );

    let path = figure_path("fig11_7_translating_wave.png");
    Figure::new(1, 3)
        .panel_size(520, 460)
        .panel(
            waterfall(&x, &t, &data, 0.25)
                .title("(a) u(x,t), c = 3")
                .x_label("x"),
        )
        .panel(energy_points(&pod, false, "(b) singular values"))
        .panel(energy_points(&pod, true, "(c) singular values (log)"))
        .save(&path)?;
    println!("Wrote {}", path.display());

    let path = figure_path("fig11_8_translating_modes.png");
    Figure::new(1, 2)
        .panel_size(640, 440)
        .panel(columns_panel(
            &x,
            &pod.modes,
            4,
            "(a) spatial modes (U)",
            "x",
        ))
        .panel(columns_panel(&t, &pod.v, 4, "(b) temporal modes (V)", "t"))
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Factor out the translation: u(x, t) = v(x − c(t)).
    let (aligned, c) = align_translation(&x, data.as_ref(), 0.0)?;
    let speed = (c[c.len() - 1] - c[0]) / (t[t.len() - 1] - t[0]);
    println!(
        "center of mass: c(0) = {:.4}, c(10) = {:.4}, speed {:.4} (true: -15, 15, 3)",
        c[0],
        c[c.len() - 1],
        speed
    );
    let pod_aligned = Pod::new(aligned.as_ref())?;
    println!(
        "aligned: sigma_2 / sigma_1 = {:.2e}, numerical rank (1e-8) = {}",
        pod_aligned.s[1] / pod_aligned.s[0],
        pod_aligned.numerical_rank(1e-8)
    );
    let truth: Vec<f64> = t.iter().map(|tj| 3.0 * tj - 15.0).collect();
    let idx: Vec<f64> = (1..=pod.len()).map(|k| k as f64).collect();
    let rel = |p: &Pod<f64>| -> Vec<f64> { p.s.iter().map(|s| s / p.s[0]).collect() };
    let path = figure_path("translation_aligned.png");
    Figure::new(1, 3)
        .panel_size(520, 460)
        .panel(
            LinePlot::new()
                .title("(a) center of mass c(t)")
                .x_label("t")
                .y_label("c")
                .series(Series::line(&t, &truth).color(BLACK).label("-15 + 3t"))
                .series(Series::points(&t, &c).color(RED).width(3).label("estimate")),
        )
        .panel(
            waterfall(&x, &t, &aligned, 0.25)
                .title("(b) aligned snapshots")
                .x_label("x"),
        )
        .panel(
            LinePlot::new()
                .title("(c) sigma_k / sigma_1")
                .x_label("mode")
                .log_y(true)
                .series(
                    Series::points(&idx, &rel(&pod))
                        .color(BLACK)
                        .width(4)
                        .label("raw"),
                )
                .series(
                    Series::points(&idx, &rel(&pod_aligned))
                        .color(BLUE)
                        .width(4)
                        .label("aligned"),
                ),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
