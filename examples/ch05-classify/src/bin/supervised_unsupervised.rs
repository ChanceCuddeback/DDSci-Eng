//! Section 5.2, supervised versus unsupervised learning (Figs. 5.7–5.8; no code
//! listing in the book, the data follow notebook `CH05_SEC02_1_Fig5p7_Fig5p8`).
//!
//! * `fig5_7_supervised_unsupervised.png`: two Gaussian clouds, well separated
//!   (top) or overlapping (bottom). Left: unlabeled data, the unsupervised task.
//!   Right: 30 of each are labeled green/magenta, the supervised (strictly,
//!   semi-supervised) task of labeling the gray rest.
//! * `fig5_8_nonlinear.png`: two interleaved half moons and two concentric rings,
//!   whose class boundaries are curves.
//!
//! The data are seeded draws (`cargo run --bin supervised_unsupervised -- <seed>`),
//! so they differ in detail from the book's. As in the notebook, the ring angles are
//! `2π · randn`, not uniform.

use ch05_classify::{GRAY, GREEN, MAGENTA, clip, dots, figure_path, randn, rng, seed_arg};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Series};

/// Markers for the points inside the axis box `xr × yr`.
fn sc(x: &[f64], y: &[f64], color: RGBColor, xr: (f64, f64), yr: (f64, f64)) -> Series {
    let (a, b) = clip(x, y, xr, yr);
    dots(&a, &b, color, 4)
}

fn main() -> anyhow::Result<()> {
    let mut r = rng(seed_arg(1)?);
    let (n1, n2) = (100, 50);
    let n = n1 + n2;
    // Ellipse 1 at (−2, 0), the wide ellipse 5 at (1, 0), ellipse 2 at (2, −2)
    // rotated by π/4.
    let x: Vec<f64> = randn(&mut r, n).iter().map(|v| v - 2.0).collect();
    let y: Vec<f64> = randn(&mut r, n).iter().map(|v| 0.5 * v).collect();
    let x5: Vec<f64> = randn(&mut r, n).iter().map(|v| 2.0 * v + 1.0).collect();
    let y5: Vec<f64> = randn(&mut r, n).iter().map(|v| 0.5 * v).collect();
    let x2: Vec<f64> = randn(&mut r, n).iter().map(|v| v + 2.0).collect();
    let y2: Vec<f64> = randn(&mut r, n).iter().map(|v| 0.2 * v - 2.0).collect();
    let (c, s) = (
        std::f64::consts::FRAC_PI_4.cos(),
        std::f64::consts::FRAC_PI_4.sin(),
    );
    let x3: Vec<f64> = x2.iter().zip(&y2).map(|(a, b)| c * a - s * b).collect();
    let y3: Vec<f64> = x2.iter().zip(&y2).map(|(a, b)| s * a + c * b).collect();

    let panel = |title: &str, left: (&[f64], &[f64]), labeled: bool| {
        let mut p = LinePlot::new()
            .title(title)
            .x_range(-6.0, 6.0)
            .y_range(-2.0, 2.0);
        let m = if labeled { 70 } else { n1 };
        let (xr, yr) = ((-6.0, 6.0), (-2.0, 2.0));
        p = p
            .series(sc(&left.0[..m], &left.1[..m], GRAY, xr, yr))
            .series(sc(&x3[..m], &y3[..m], GRAY, xr, yr));
        if labeled {
            p = p
                .series(sc(&left.0[70..n1], &left.1[70..n1], GREEN, xr, yr))
                .series(sc(&x3[70..n1], &y3[70..n1], MAGENTA, xr, yr));
        }
        p
    };
    let path = figure_path("fig5_7_supervised_unsupervised.png");
    Figure::new(2, 2)
        .panel_size(520, 300)
        .panel(panel("(a) unsupervised, separated", (&x, &y), false))
        .panel(panel("(b) supervised, separated", (&x, &y), true))
        .panel(panel("(c) unsupervised, overlapping", (&x5, &y5), false))
        .panel(panel("(d) supervised, overlapping", (&x5, &y5), true))
        .save(&path)?;
    println!("wrote {}", path.display());

    // Fig. 5.8: half moons and rings.
    let m = 300;
    let mx1: Vec<f64> = randn(&mut r, m).iter().map(|v| 1.5 * v - 1.5).collect();
    let my1: Vec<f64> = randn(&mut r, m)
        .iter()
        .zip(&mx1)
        .map(|(e, x)| 1.2 * e + (x + 1.5).powi(2) - 7.0)
        .collect();
    let mx2: Vec<f64> = randn(&mut r, m).iter().map(|v| 1.5 * v + 1.5).collect();
    let my2: Vec<f64> = randn(&mut r, m)
        .iter()
        .zip(&mx2)
        .map(|(e, x)| 1.2 * e - (x - 1.5).powi(2) + 7.0)
        .collect();
    let radius: Vec<f64> = randn(&mut r, m).iter().map(|v| 7.0 + v).collect();
    let th: Vec<f64> = randn(&mut r, m)
        .iter()
        .map(|v| std::f64::consts::TAU * v)
        .collect();
    let xr: Vec<f64> = radius.iter().zip(&th).map(|(a, t)| a * t.cos()).collect();
    let yr: Vec<f64> = radius.iter().zip(&th).map(|(a, t)| a * t.sin()).collect();
    let x5 = randn(&mut r, m);
    let y5 = randn(&mut r, m);
    let path = figure_path("fig5_8_nonlinear.png");
    Figure::new(2, 1)
        .panel_size(600, 420)
        .panel(
            LinePlot::new()
                .title("(a) half moons")
                .x_range(-6.0, 6.0)
                .y_range(-12.0, 12.0)
                .series(sc(&mx1, &my1, GREEN, (-6.0, 6.0), (-12.0, 12.0)))
                .series(sc(&mx2, &my2, MAGENTA, (-6.0, 6.0), (-12.0, 12.0))),
        )
        .panel(
            LinePlot::new()
                .title("(b) concentric rings")
                .x_range(-10.0, 10.0)
                .y_range(-10.0, 10.0)
                .series(sc(&xr, &yr, GREEN, (-10.0, 10.0), (-10.0, 10.0)))
                .series(sc(&x5, &y5, MAGENTA, (-10.0, 10.0), (-10.0, 10.0))),
        )
        .save(&path)?;
    println!("wrote {}", path.display());
    Ok(())
}
