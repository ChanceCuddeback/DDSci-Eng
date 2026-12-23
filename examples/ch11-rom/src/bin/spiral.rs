//! Section 11.5, Figs 11.9–11.13 (Codes 11.6–11.7): POD of a rotating spiral wave.
//!
//! `u = tanh(r) cos(∠(x + iy) − r + j/10) · exp(−0.01 r²)` on a `100 × 100` grid over
//! `[−20, 20]²`, for `j = 1, …, 100`. Rotation is a phase shift of the single angular
//! harmonic `cos θ`, so `u` is exactly rank two (Figs 11.10–11.11). The same rotating
//! shape seen through `|u|` has every even harmonic and its singular values decay
//! slowly; `u⁵` holds harmonics 1, 3 and 5 and is rank six (Figs 11.12–11.13).
//!
//! Differences from the book: grayscale images (the book uses `hot` for Fig. 11.9);
//! modes are scaled to their own range rather than `caxis([-0.03 0.03])`, so the
//! round-off modes 3 and 4 of `u` (Fig. 11.11) show as flat gray with a few outlier
//! pixels rather than as noise. The notebook
//! (`CH11_SEC05_1_Invariance`) stops after Fig. 11.11 and the three panels of
//! Fig. 11.9; it does not compute the `|u|` and `u⁵` decompositions.
//!
//! Run: `cargo run -p ch11-rom --bin spiral`

use ch11_rom::{figure_path, spiral, spiral_image, spiral_snapshots};
use skeg_lab::Mat;
use skeg_lab::plot::plotters::style::{BLACK, BLUE, RED};
use skeg_lab::plot::{Figure, ImagePlot, LinePlot, Series};
use skeg_lab::rom::Pod;

fn flip_up(img: &Mat) -> Mat {
    let n = img.nrows();
    Mat::from_fn(n, img.ncols(), |i, j| img[(n - 1 - i, j)])
}

fn v_panel(pod: &Pod<f64>, title: &str) -> LinePlot {
    let mut p = LinePlot::new().title(title).x_label("snapshot j");
    let idx: Vec<f64> = (1..=pod.v.nrows()).map(|k| k as f64).collect();
    for k in 0..4 {
        let y: Vec<f64> = (0..pod.v.nrows()).map(|i| pod.v[(i, k)]).collect();
        p = p.series(
            Series::line(&idx, &y)
                .width(2)
                .label(format!("mode {}", k + 1)),
        );
    }
    p
}

fn sigma_panel(pods: &[(&Pod<f64>, &str)], log: bool, title: &str) -> LinePlot {
    let mut p = LinePlot::new()
        .title(title)
        .x_label("mode")
        .y_label("100 sigma_k / sum sigma")
        .log_y(log)
        .x_range(0.0, 40.0);
    for ((pod, label), color) in pods.iter().zip([BLACK, RED, BLUE]) {
        let pct: Vec<f64> = pod.energy_percent().into_iter().take(40).collect();
        let idx: Vec<f64> = (1..=pct.len()).map(|k| k as f64).collect();
        p = p.series(
            Series::points(&idx, &pct)
                .color(color)
                .width(3)
                .label(*label),
        );
    }
    p
}

fn mode_image(pod: &Pod<f64>, k: usize, field: &str) -> ImagePlot {
    let col: Vec<f64> = (0..pod.modes.nrows()).map(|i| pod.modes[(i, k)]).collect();
    ImagePlot::new(spiral_image(&col))
        .title(format!("{field}: mode {}", k + 1))
        .symmetric()
}

fn main() -> anyhow::Result<()> {
    // Fig. 11.9: the three fields at phase 0.
    let u = spiral(0.0);
    let path = figure_path("fig11_9_spiral.png");
    Figure::new(1, 3)
        .panel_size(420, 440)
        .panel(ImagePlot::new(flip_up(&u)).title("(a) u(x,y)"))
        .panel(
            ImagePlot::new(flip_up(&Mat::from_fn(100, 100, |i, j| u[(i, j)].abs())))
                .title("(b) |u(x,y)|"),
        )
        .panel(
            ImagePlot::new(flip_up(&Mat::from_fn(100, 100, |i, j| u[(i, j)].powi(5))))
                .title("(c) u(x,y)^5"),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());

    let pod = Pod::new(spiral_snapshots(|v| v).as_ref())?;
    let pod_abs = Pod::new(spiral_snapshots(f64::abs).as_ref())?;
    let pod_5 = Pod::new(spiral_snapshots(|v| v.powi(5)).as_ref())?;
    for (name, p) in [("u", &pod), ("|u|", &pod_abs), ("u^5", &pod_5)] {
        println!(
            "{name:>4}: sigma_k / sigma_1 for k = 2..8: {:?}; numerical rank (1e-10): {}",
            p.s[1..8]
                .iter()
                .map(|s| format!("{:.1e}", s / p.s[0]))
                .collect::<Vec<_>>(),
            p.numerical_rank(1e-10)
        );
    }

    // Fig. 11.10: V and the singular values of u.
    let path = figure_path("fig11_10_spiral_svd.png");
    Figure::new(3, 1)
        .panel_size(900, 330)
        .panel(v_panel(&pod, "(a) temporal modes V, u"))
        .panel(sigma_panel(&[(&pod, "u")], false, "(b) singular values"))
        .panel(sigma_panel(
            &[(&pod, "u")],
            true,
            "(c) singular values (log)",
        ))
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Fig. 11.11: first four modes of u.
    let path = figure_path("fig11_11_spiral_modes.png");
    Figure::new(2, 2)
        .panel_size(420, 440)
        .panel(mode_image(&pod, 0, "u"))
        .panel(mode_image(&pod, 1, "u"))
        .panel(mode_image(&pod, 2, "u"))
        .panel(mode_image(&pod, 3, "u"))
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Fig. 11.12: |u| and u^5.
    let pods = [(&pod_abs, "|u|"), (&pod_5, "u^5")];
    let path = figure_path("fig11_12_spiral_abs_quintic.png");
    Figure::new(2, 2)
        .panel_size(620, 420)
        .panel(sigma_panel(&pods, false, "(a) singular values"))
        .panel(sigma_panel(&pods, true, "(b) singular values (log)"))
        .panel(v_panel(&pod_abs, "(c) temporal modes V, |u|"))
        .panel(v_panel(&pod_5, "(d) temporal modes V, u^5"))
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Fig. 11.13: first four modes of |u| (top) and u^5 (bottom).
    let path = figure_path("fig11_13_spiral_abs_quintic_modes.png");
    let mut fig = Figure::new(2, 4).panel_size(340, 360);
    for (p, field) in [(&pod_abs, "|u|"), (&pod_5, "u^5")] {
        for k in 0..4 {
            fig = fig.panel(mode_image(p, k, field));
        }
    }
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
