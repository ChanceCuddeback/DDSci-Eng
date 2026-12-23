//! Section 4.6 (Codes 4.17–4.18, Figs. 4.18–4.19): averaging regressions over many
//! noise draws ("k-fold" in the book's sense: average the loadings over k fits),
//! thresholding the averaged model, and testing it by inter- and extrapolation.
//!
//! The parabola `x²` on `[0, 4]` is fitted with 21 polynomial terms by `pinv`,
//! backslash and the LASSO for 2, 10 and 100 noise draws (σ = 0.2), as in Code 4.17.
//! The LASSO finds the quadratic model from the first draws (Fig. 4.18's bottom row);
//! thresholding the averaged loadings at 0.2 (Code 4.18) and testing on `[0, 4]` and
//! `[4, 8]` shows it generalizing, with ~1% extrapolation error, where the
//! least-squares models fail by many orders of magnitude (Fig. 4.19).
//!
//! The least-squares averages do not settle on `x²` here. The mean of `pinv` fits
//! converges to `pinv(Φ) x²`, which the rank-truncated pseudoinverse spreads over
//! several low powers, and backslash keeps a different set of pivot columns from draw
//! to draw. The book reports quadratic-plus-cubic and pure-quadratic averages for the
//! two; both depend on rank decisions for singular values right at the cut-off, which
//! differ between implementations.
//!
//! The book's MATLAB is followed where the notebook departs from it:
//! * the LASSO is MATLAB's `lasso(phi, f, 'Lambda', 0.1)`, which standardizes the
//!   columns; the notebook's unstandardized `Lasso(alpha=1)` spreads small weights
//!   over the high powers instead (`--sklearn` to use it);
//! * backslash is the basic solution from column-pivoted QR
//!   (`skeg_lab_core::linalg::backslash`); the notebook's `lstsq` is SVD-based and matches
//!   `pinv`;
//! * the "Thresholded" plot shows the thresholded loadings (the notebook redraws the
//!   unthresholded ones), and LASSO predictions include the intercept.

use ch04_regression::{apply, figure_path, pinv_fit, randn, rel_error, rng};
use skeg_lab::Mat;
use skeg_lab::core::grid::linspace;
use skeg_lab::core::linalg::backslash;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab::regression::vandermonde;
use skeg_lab::sparse::{LassoOptions, lasso};

const METHODS: [&str; 3] = ["pinv", "backslash", "LASSO"];

fn main() -> anyhow::Result<()> {
    let (n, m) = (100, 21);
    let x = linspace(0.0, 4.0, n);
    let truth: Vec<f64> = x.iter().map(|v| v * v).collect();
    let phi = vandermonde(&x, m);
    let sklearn = std::env::args().any(|a| a == "--sklearn");
    let (lasso_alpha, lasso_opts) = if sklearn {
        (
            1.0,
            LassoOptions {
                tol: 1e-4,
                ..LassoOptions::default()
            },
        )
    } else {
        (
            0.1,
            LassoOptions {
                standardize: true,
                ..LassoOptions::default()
            },
        )
    };
    let mut r = rng(46);
    let idx: Vec<f64> = (0..m).map(|j| j as f64).collect();

    // Code 4.17, Fig. 4.18: mean loadings for 2, 10, 100 draws (rows: methods, columns: draws).
    let trials = [2, 10, 100];
    let mut means = vec![vec![vec![0.0; m]; trials.len()]; METHODS.len()];
    for (t, &count) in trials.iter().enumerate() {
        for _ in 0..count {
            let f: Vec<f64> = truth
                .iter()
                .zip(randn(n, &mut r))
                .map(|(v, z)| v + 0.2 * z)
                .collect();
            let fm = Mat::from_fn(n, 1, |i, _| f[i]);
            let qr: Vec<f64> = backslash(phi.as_ref(), fm.as_ref())
                .col(0)
                .iter()
                .copied()
                .collect();
            let fit = lasso(phi.as_ref(), &f, lasso_alpha, &lasso_opts)?;
            let mut las = fit.coef;
            las[0] += fit.intercept;
            for (k, a) in [pinv_fit(phi.as_ref(), &f), qr, las].iter().enumerate() {
                for (acc, v) in means[k][t].iter_mut().zip(a) {
                    *acc += v / f64::from(count);
                }
            }
        }
    }
    let mut fig = Figure::new(3, 3).panel_size(480, 320);
    for (k, name) in METHODS.iter().enumerate() {
        for (t, &count) in trials.iter().enumerate() {
            fig = fig.panel(
                LinePlot::new()
                    .title(format!("{name}, mean of {count}"))
                    .series(Series::bars(&idx, &means[k][t]).color(PALETTE[k])),
            );
        }
    }
    let path = figure_path("kfold_loadings.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());

    // Code 4.18, Fig. 4.19: the 100-draw averages, unthresholded and thresholded at 0.2.
    let full: Vec<&Vec<f64>> = (0..3).map(|k| &means[k][2]).collect();
    let thresholded: Vec<Vec<f64>> = full
        .iter()
        .map(|a| a.iter().map(|&v| if v > 0.2 { v } else { 0.0 }).collect())
        .collect();
    let grouped = |sets: &[&Vec<f64>], title: &str| {
        let mut p = LinePlot::new()
            .title(title.to_string())
            .x_label("term j (x^j)");
        for (k, a) in sets.iter().enumerate() {
            let xs: Vec<f64> = idx.iter().map(|j| j + (k as f64 - 1.0) * 0.27).collect();
            p = p.series(
                Series::bars(&xs, a)
                    .width(25)
                    .color(PALETTE[k])
                    .label(METHODS[k]),
            );
        }
        p
    };
    let thr_refs: Vec<&Vec<f64>> = thresholded.iter().collect();
    let path = figure_path("kfold_thresholded.png");
    Figure::new(1, 2)
        .panel_size(700, 420)
        .panel(grouped(&full, "Mean loadings (100 draws)"))
        .panel(grouped(&thr_refs, "Thresholded at 0.2"))
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Fig. 4.19: interpolation on [0, 4] and extrapolation to [4, 8].
    let xs = linspace(0.0, 8.0, 200);
    let (x_i, x_e) = xs.split_at(100);
    let (phi_i, phi_e) = (vandermonde(x_i, m), vandermonde(x_e, m));
    let f_i: Vec<f64> = x_i.iter().map(|v| v * v).collect();
    let f_e: Vec<f64> = x_e.iter().map(|v| v * v).collect();
    let models: Vec<&Vec<f64>> = full.iter().copied().chain(&thresholded).collect();
    let labels = [
        "pinv",
        "backslash",
        "LASSO",
        "pinv thr",
        "bs thr",
        "LASSO thr",
    ];
    let (mut ei, mut ee) = (Vec::new(), Vec::new());
    println!("model        interpolation  extrapolation");
    for (a, label) in models.iter().zip(labels) {
        ei.push(rel_error(&f_i, &apply(phi_i.as_ref(), a)));
        ee.push(rel_error(&f_e, &apply(phi_e.as_ref(), a)));
        println!(
            "{label:<11}  {:13.3e}  {:13.3e}",
            ei.last().unwrap(),
            ee.last().unwrap()
        );
    }
    let bar = |v: &[f64], title: &str, top: Option<f64>| {
        let p = v
            .iter()
            .zip(labels)
            .zip(1..)
            .fold(LinePlot::new(), |p, ((&e, label), i)| {
                p.series(Series::bars(&[f64::from(i)], &[e]).label(label))
            })
            .title(title.to_string())
            .x_label("model");
        match top {
            Some(t) => p.y_range(0.0, t),
            None => p,
        }
    };
    let path = figure_path("kfold_errors.png");
    Figure::new(2, 2)
        .panel_size(560, 360)
        .panel(bar(&ei, "Interpolation error", None))
        .panel(bar(&ee, "Extrapolation error", None))
        .panel(bar(&ei, "Interpolation error (zoom)", Some(0.01)))
        .panel(bar(&ee, "Extrapolation error (zoom)", Some(0.1)))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
