//! Section 4.4 (Codes 4.12–4.14, Figs. 4.13–4.15): fitting the parabola `f = x²` on
//! `[0, 4]` from noisy samples with a 20-term polynomial library `Φ = [1, x, …, x¹⁹]`,
//! comparing regressions over 100 noise realizations.
//!
//! * pseudoinverse (`pinv`) and MATLAB's backslash, the basic solution from
//!   column-pivoted QR (NumPy's `lstsq` is SVD-based and behaves like `pinv`),
//! * elastic net with `l1_ratio = 0.1` and `α = 1, 0.8` (scikit-learn's objective),
//! * Huber regression (the notebook's stand-in for MATLAB's `robustfit`),
//! * ridge (`α = 1`).
//!
//! Least squares spreads weight over all 20 terms and changes wildly between noise
//! draws; the penalized fits are much more stable. The last figure fixes `pinv` and
//! varies the number of terms: error drops sharply once `x²` is in the library.
//!
//! The notebook computes the penalized fits' predictions as `Φ @ coef_`, dropping
//! the fitted intercept; here predictions include it. Its model-order sweep fills one
//! column fewer than it allocates, so its first box is the all-zero model; here the
//! library has 1 to 10 terms.

use ch04_regression::{apply, figure_path, pinv_fit, randn, rel_error, rng};
use skeg_lab::Mat;
use skeg_lab::core::grid::linspace;
use skeg_lab::core::linalg::backslash;
use skeg_lab::plot::{BoxPlot, Figure, LinePlot, Series};
use skeg_lab::regression::{HuberOptions, LbfgsOptions, huber, ridge, vandermonde};
use skeg_lab::sparse::{LassoOptions, elastic_net};

fn main() -> anyhow::Result<()> {
    let (n, m) = (100, 20);
    let x = linspace(0.0, 4.0, n);
    let truth: Vec<f64> = x.iter().map(|v| v * v).collect();
    let phi = vandermonde(&x, m);
    let mut r = rng(44);

    // Fig. 4.13: pinv loadings for four noise draws (σ = 0.1).
    let mut fig = Figure::new(2, 2).panel_size(560, 360);
    let idx: Vec<f64> = (0..m).map(|j| j as f64).collect();
    for k in 0..4 {
        let fnoisy: Vec<f64> = truth
            .iter()
            .zip(randn(n, &mut r))
            .map(|(t, z)| t + 0.1 * z)
            .collect();
        let a = pinv_fit(phi.as_ref(), &fnoisy);
        println!(
            "draw {k}: relative error vs x² {:.4}, max |a_j| = {:.3}",
            rel_error(&truth, &apply(phi.as_ref(), &a)),
            a.iter().fold(0.0f64, |mx, v| mx.max(v.abs()))
        );
        fig = fig.panel(
            LinePlot::new()
                .title(format!("pinv loadings, noise draw {}", k + 1))
                .x_label("term j (x^j)")
                .series(Series::bars(&idx, &a)),
        );
    }
    let path = figure_path("compare_pinv_draws.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());

    // Code 4.13, Figs. 4.14–4.15(a): six regressions over 100 draws (σ = 0.2).
    let names = [
        "pinv",
        "backslash",
        "elastic net α=1",
        "elastic net α=0.8",
        "Huber",
        "ridge",
    ];
    let mut coefs: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); m]; names.len()];
    let mut errors: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    let enet_opts = LassoOptions {
        tol: 1e-4,
        max_iter: 100_000,
        ..LassoOptions::default()
    };
    let huber_opts = HuberOptions {
        lbfgs: LbfgsOptions {
            max_iter: 2000,
            ..LbfgsOptions::default()
        },
        ..HuberOptions::default()
    };
    for _ in 0..100 {
        let f: Vec<f64> = truth
            .iter()
            .zip(randn(n, &mut r))
            .map(|(t, z)| t + 0.2 * z)
            .collect();
        let fm = Mat::from_fn(n, 1, |i, _| f[i]);
        let qr: Vec<f64> = backslash(phi.as_ref(), fm.as_ref())
            .col(0)
            .iter()
            .copied()
            .collect();
        let pinv = pinv_fit(phi.as_ref(), &f);
        let en1 = elastic_net(phi.as_ref(), &f, 1.0, 0.1, &enet_opts)?;
        let en08 = elastic_net(phi.as_ref(), &f, 0.8, 0.1, &enet_opts)?;
        let hub = huber(phi.as_ref(), &f, &huber_opts)?;
        let rid = ridge(phi.as_ref(), &f, 1.0, true)?;
        let fits: [(Vec<f64>, Vec<f64>); 6] = [
            (apply(phi.as_ref(), &pinv), pinv.clone()),
            (apply(phi.as_ref(), &qr), qr.clone()),
            (en1.predict(phi.as_ref()), en1.coef.clone()),
            (en08.predict(phi.as_ref()), en08.coef.clone()),
            (hub.model.predict(phi.as_ref()), hub.model.coef.clone()),
            (rid.predict(phi.as_ref()), rid.coef.clone()),
        ];
        for (k, (pred, c)) in fits.iter().enumerate() {
            errors[k].push(rel_error(&f, pred));
            for (j, v) in c.iter().enumerate() {
                coefs[k][j].push(*v);
            }
        }
    }
    println!("\nRelative error vs noisy data over 100 draws (median):");
    for (name, e) in names.iter().zip(&errors) {
        println!(
            "  {name:<18} {:.4}",
            skeg_lab::core::stats::median(e.iter().copied())
        );
    }

    let mut fig = Figure::new(3, 2).panel_size(620, 380);
    for (name, c) in names.iter().zip(&coefs) {
        fig = fig.panel(
            BoxPlot::new(c)
                .title(format!("{name}: loadings"))
                .x_label("box j: coefficient of x^(j-1)"),
        );
    }
    let path = figure_path("compare_regression_loadings.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());

    // Code 4.14, Fig. 4.15(b): pinv with 1..10 terms, 100 draws each (σ = 0.1), error vs x².
    let orders: Vec<Vec<f64>> = (1..=10)
        .map(|terms| {
            let phi_k = vandermonde(&x, terms);
            (0..100)
                .map(|_| {
                    let f: Vec<f64> = truth
                        .iter()
                        .zip(randn(n, &mut r))
                        .map(|(t, z)| t + 0.1 * z)
                        .collect();
                    let a = pinv_fit(phi_k.as_ref(), &f);
                    rel_error(&truth, &apply(phi_k.as_ref(), &a))
                })
                .collect()
        })
        .collect();
    let path = figure_path("compare_regression_errors.png");
    Figure::new(1, 2)
        .panel_size(620, 420)
        .panel(
            BoxPlot::new(&errors)
                .title("Error: pinv, backslash, EN 1, EN 0.8, Huber, ridge")
                .x_label("method"),
        )
        .panel(
            BoxPlot::new(&orders)
                .title("pinv error vs number of terms")
                .x_label("terms in library")
                .y_range(0.0, 0.05),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
