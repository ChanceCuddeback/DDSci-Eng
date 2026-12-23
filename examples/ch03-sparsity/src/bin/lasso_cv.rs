//! Section 3.5: LASSO with cross-validation (Fig. 3.12).
//!
//! Only 2 of 10 predictors matter. Least squares assigns weight to all of them.
//! LASSO, with its penalty chosen by 10-fold cross-validation, zeroes most of the
//! others; refitting least squares on its support removes the shrinkage bias.
//!
//! Run: `cargo run -p ch03-sparsity --bin lasso_cv`

use ch03_sparsity::{figure_path, randn, randn_mat, rng};
use skeg_lab::core::grid::logspace;
use skeg_lab::core::linalg::pinv;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab::sparse::{LassoOptions, debias, lasso, lasso_cv};

fn main() -> anyhow::Result<()> {
    let mut r = rng(100);
    let a = randn_mat(100, 10, &mut r);
    let x_true = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
    let noise = randn(100, &mut r);
    let b: Vec<f64> = (0..100)
        .map(|i| (0..10).map(|j| a[(i, j)] * x_true[j]).sum::<f64>() + 2.0 * noise[i])
        .collect();

    let alphas = logspace(-4.0, -0.5, 30);
    let opts = LassoOptions::default();
    let cv = lasso_cv(a.as_ref(), &b, &alphas, 10, &opts)?;
    let fit = lasso(a.as_ref(), &b, cv.best_alpha, &opts)?;
    let debiased = debias(a.as_ref(), &b, &fit.coef)?;
    let p = pinv(a.as_ref())?;
    let l2: Vec<f64> = (0..10)
        .map(|j| (0..100).map(|i| p[(j, i)] * b[i]).sum())
        .collect();
    println!("best alpha {:.4}", cv.best_alpha);
    println!(
        "{:>3} {:>7} {:>8} {:>8} {:>8}",
        "j", "true", "L2", "LASSO", "debiased"
    );
    for j in 0..10 {
        println!(
            "{j:>3} {:>7.2} {:>8.4} {:>8.4} {:>8.4}",
            x_true[j], l2[j], fit.coef[j], debiased[j]
        );
    }

    let se: Vec<f64> = cv.std_score.iter().map(|s| s / 10f64.sqrt()).collect();
    let upper: Vec<f64> = cv.mean_score.iter().zip(&se).map(|(m, s)| m + s).collect();
    let lower: Vec<f64> = cv.mean_score.iter().zip(&se).map(|(m, s)| m - s).collect();
    let best = cv
        .mean_score
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let black = skeg_lab::plot::plotters::style::BLACK;
    let gray = skeg_lab::plot::plotters::style::RGBColor(128, 128, 128);
    let cv_plot = LinePlot::new()
        .title("10-fold cross-validation")
        .x_label("alpha")
        .y_label("CV score ± std error")
        .log_x(true)
        .series(Series::line(&alphas, &cv.mean_score).color(PALETTE[1]))
        .series(Series::line(&alphas, &upper).dashed().color(black))
        .series(Series::line(&alphas, &lower).dashed().color(black))
        .series(
            Series::line(&[alphas[0], alphas[29]], &[best, best])
                .dashed()
                .color(gray),
        );
    let idx = |off: f64| (0..10).map(|j| f64::from(j) + off).collect::<Vec<_>>();
    let bars =
        |off: f64, v: &[f64], c, l: &str| Series::bars(&idx(off), v).width(20).color(c).label(l);
    let coef_plot = LinePlot::new()
        .title("Coefficients")
        .x_label("predictor")
        .series(bars(-0.3, &x_true, black, "true"))
        .series(bars(-0.1, &l2, PALETTE[2], "least squares"))
        .series(bars(0.1, &fit.coef, PALETTE[1], "LASSO"))
        .series(bars(0.3, &debiased, PALETTE[0], "debiased"));
    let path = figure_path("lasso_cv.png");
    Figure::new(1, 2)
        .panel_size(640, 520)
        .panel(cv_plot)
        .panel(coef_plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
