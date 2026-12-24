//! Section 4.5 (Fig. 4.16 and Codes 4.15–4.16, Fig. 4.17): the Pareto front, and why
//! models must be judged on data they were not fitted to.
//!
//! The first figure is the book's schematic of the Pareto front: for each `x`
//! (model complexity) many models reach different errors `y`; the best ones (magenta)
//! trace the front `y ≈ 1/x`, and the shaded box marks the trade-off region worth
//! considering.
//!
//! The second fits `x²` on `[0, 4]` from noisy samples with 1 to 30 polynomial terms
//! and evaluates each fit on the same interval (interpolation) and on `[4, 8]`
//! (extrapolation). Interpolation error barely changes once `x²` is in the library;
//! extrapolation error explodes with every extra term, by up to dozens of orders of
//! magnitude.
//!
//! As in Code 4.16 the notebook allocates `jj + 1` columns but fills `jj`, so its
//! first box is the all-zero model; here the library has 1 to 30 terms.

use ch04_regression::{apply, figure_path, pinv_fit, rand_mat, randn, rel_error, rng};
use skeg_lab::core::grid::{arange, linspace};
use skeg_lab::plot::plotters::style::{BLACK, RGBColor};
use skeg_lab::plot::{BoxPlot, Figure, LinePlot, Series};
use skeg_lab::regression::vandermonde;

fn main() -> anyhow::Result<()> {
    let mut r = rng(45);

    // Fig. 4.16: Pareto front schematic.
    let x = arange(0.2, 5.0, 0.1);
    let front: Vec<f64> = x.iter().map(|v| 1.0 / v).collect();
    let best: Vec<f64> = front
        .iter()
        .zip(randn(x.len(), &mut r))
        .map(|(f, z)| f + 0.5 * z)
        .collect();
    let (mut xo, mut yo) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        let u = rand_mat(1, x.len(), &mut r);
        for (k, (&xv, &bv)) in x.iter().zip(&best).enumerate() {
            xo.push(xv);
            yo.push(bv + 2.0 * u[(0, k)] + 1.0);
        }
    }
    let rect_x = [0.5, 1.4, 1.4, 0.5, 0.5];
    let rect_y = [0.4, 0.4, 2.0, 2.0, 0.4];
    let path = figure_path("pareto_front.png");
    Figure::new(1, 1)
        .panel_size(640, 600)
        .panel(
            LinePlot::new()
                .title("Pareto front (schematic)")
                .x_label("model complexity")
                .y_label("error")
                .x_range(0.2, 4.0)
                .y_range(0.0, 5.5)
                .series(
                    Series::points(&xo, &yo)
                        .color(RGBColor(80, 200, 80))
                        .width(4),
                )
                .series(
                    Series::points(&x, &best)
                        .color(RGBColor(220, 0, 220))
                        .width(5),
                )
                .series(Series::line(&x, &front).color(BLACK).label("y = 1/x"))
                .series(
                    Series::line(&rect_x, &rect_y)
                        .color(BLACK)
                        .width(1)
                        .label("trade-off region"),
                ),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Codes 4.15–4.16, Fig. 4.17: interpolation on [0, 4] vs extrapolation to [4, 8].
    let xs = linspace(0.0, 8.0, 200);
    let (x_train, x_test) = xs.split_at(100);
    let f_train: Vec<f64> = x_train.iter().map(|v| v * v).collect();
    let f_test: Vec<f64> = x_test.iter().map(|v| v * v).collect();
    let max_terms = 30;
    let mut interp: Vec<Vec<f64>> = Vec::with_capacity(max_terms);
    let mut extrap: Vec<Vec<f64>> = Vec::with_capacity(max_terms);
    for terms in 1..=max_terms {
        let phi_i = vandermonde(x_train, terms);
        let phi_e = vandermonde(x_test, terms);
        let (mut ei, mut ee) = (Vec::new(), Vec::new());
        for _ in 0..100 {
            let fn_train: Vec<f64> = f_train
                .iter()
                .zip(randn(100, &mut r))
                .map(|(f, z)| f + 0.1 * z)
                .collect();
            let a = pinv_fit(phi_i.as_ref(), &fn_train);
            ei.push(rel_error(&f_train, &apply(phi_i.as_ref(), &a)));
            ee.push(rel_error(&f_test, &apply(phi_e.as_ref(), &a)));
        }
        interp.push(ei);
        extrap.push(ee);
    }
    let med = |v: &[f64]| skeg_lab::core::stats::median(v.iter().copied());
    println!("terms  median interpolation error  median extrapolation error");
    for k in [1, 2, 3, 5, 10, 20, 30] {
        println!(
            "{k:5}  {:28.3e}  {:26.3e}",
            med(&interp[k - 1]),
            med(&extrap[k - 1])
        );
    }
    let log_extrap: Vec<Vec<f64>> = extrap
        .iter()
        .map(|e| e.iter().map(|v| (v + 1.0).ln()).collect())
        .collect();
    let path = figure_path("cross_validate.png");
    Figure::new(2, 2)
        .panel_size(640, 400)
        .panel(
            BoxPlot::new(&interp)
                .title("Interpolation error")
                .x_label("terms")
                .y_range(0.0, 0.7),
        )
        .panel(
            BoxPlot::new(&interp)
                .title("Interpolation error (zoom)")
                .x_label("terms")
                .y_range(0.0, 0.02),
        )
        .panel(
            BoxPlot::new(&extrap)
                .title("Extrapolation error")
                .x_label("terms")
                .hide_fliers(),
        )
        .panel(
            BoxPlot::new(&log_extrap)
                .title("ln(extrapolation error + 1)")
                .x_label("terms")
                .y_range(0.0, 30.0),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
