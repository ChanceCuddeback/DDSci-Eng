//! Section 4.3 (Codes 4.9–4.11, Figs. 4.9, 4.10 and 4.12): regression for under- and
//! overdetermined systems `A x = b`.
//!
//! * **Underdetermined** (20 equations, 100 unknowns): the minimum-L2 solution (the
//!   pseudoinverse) spreads small values over every entry, while the minimum-L1
//!   solution (basis pursuit) is sparse: at most 20 nonzeros.
//! * **Overdetermined** (500 × 100): adding `λ‖x‖₁` to the residual norm `‖Ax − b‖₂`
//!   drives more coefficients exactly to zero as `λ` grows.
//! * **Matrix right-hand side** (300 × 60 unknowns, 20 columns): the same with
//!   `‖AX − B‖_F + λ Σ|X_ij|`.
//!
//! The notebook gives these non-smooth objectives to SLSQP and BFGS, which stop near
//! but not at the optimum, so its "zeros" are only small. Here basis pursuit is solved
//! by interior point with a certified polish and the penalized problems by the
//! square-root LASSO (`skeg_lab_sparse::sqrt_lasso`), so zeros are exact. For the matrix
//! case the notebook's `np.linalg.norm(matrix, ord=2)` is the spectral norm and
//! `ord=1` the largest column sum; the Frobenius and entry-wise norms are used here, so
//! that the L1 penalty acts on every entry as in the vector case.

use ch04_regression::{figure_path, histogram_bars, rand_mat, rng};
use skeg_lab::Mat;
use skeg_lab::core::linalg::pinv;
use skeg_lab::plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
use skeg_lab::sparse::{BpOptions, basis_pursuit, sqrt_lasso};

fn bars_and_hist(
    x: &[f64],
    name: &str,
    bins: usize,
    hist_range: Option<(f64, f64)>,
) -> [LinePlot; 2] {
    let idx: Vec<f64> = (0..x.len()).map(|i| i as f64).collect();
    let (centers, counts) = histogram_bars(x, bins);
    let mut hist = LinePlot::new()
        .title(format!("{name}: histogram"))
        .series(Series::bars(&centers, &counts));
    if let Some((lo, hi)) = hist_range {
        hist = hist.x_range(lo, hi);
    }
    [
        LinePlot::new()
            .title(name.to_string())
            .x_label("index")
            .series(Series::bars(&idx, x)),
        hist,
    ]
}

fn nonzeros(x: &[f64]) -> usize {
    x.iter().filter(|v| v.abs() > 1e-10).count()
}

fn main() -> anyhow::Result<()> {
    let mut r = rng(3);

    // Code 4.11, Fig. 4.12: underdetermined, 20 equations, 100 unknowns.
    let a = rand_mat(20, 100, &mut r);
    let b: Vec<f64> = (0..20).map(|_| rand_mat(1, 1, &mut r)[(0, 0)]).collect();
    let bm = Mat::from_fn(20, 1, |i, _| b[i]);
    let x2: Vec<f64> = (pinv(a.as_ref())? * &bm).col(0).iter().copied().collect();
    let x1 = basis_pursuit(a.as_ref(), &b, 0.0, &BpOptions::default())?;
    let norm = |x: &[f64], p: f64| x.iter().map(|v| v.abs().powf(p)).sum::<f64>().powf(1.0 / p);
    println!("Underdetermined 20 × 100:");
    println!(
        "  min ‖x‖₂: ‖x‖₂ = {:.4}, ‖x‖₁ = {:.4}, nonzeros {}",
        norm(&x2, 2.0),
        norm(&x2, 1.0),
        nonzeros(&x2)
    );
    println!(
        "  min ‖x‖₁: ‖x‖₂ = {:.4}, ‖x‖₁ = {:.4}, nonzeros {} (certified: {})",
        norm(&x1.x, 2.0),
        norm(&x1.x, 1.0),
        nonzeros(&x1.x),
        x1.certified
    );
    let mut fig = Figure::new(2, 2).panel_size(620, 380);
    let [p2, h2] = bars_and_hist(&x2, "min ‖x‖₂ (pinv)", 40, None);
    let [p1, h1] = bars_and_hist(&x1.x, "min ‖x‖₁ (basis pursuit)", 40, None);
    fig = fig.panel(p2).panel(p1).panel(h2).panel(h1);
    let path = figure_path("underdetermined_l2_l1.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());

    // Code 4.9, Fig. 4.9: overdetermined, 500 equations, 100 unknowns, λ = 0, 0.1, 0.5.
    let a = rand_mat(500, 100, &mut r);
    let b = rand_mat(500, 1, &mut r);
    println!("\nOverdetermined 500 × 100, min ‖Ax − b‖₂ + λ‖x‖₁:");
    let mut fig = Figure::new(3, 2).panel_size(620, 330);
    for lambda in [0.0, 0.1, 0.5] {
        let sol = sqrt_lasso(a.as_ref(), b.as_ref(), lambda, 1e-12)?;
        let x: Vec<f64> = sol.x.col(0).iter().copied().collect();
        println!(
            "  λ = {lambda}: residual {:.4}, ‖x‖₁ = {:.4}, nonzeros {}",
            sol.residual_norm,
            norm(&x, 1.0),
            nonzeros(&x)
        );
        let [p, h] = bars_and_hist(&x, &format!("λ = {lambda}"), 20, Some((-0.15, 0.15)));
        fig = fig.panel(p).panel(h);
    }
    let path = figure_path("overdetermined_lambda.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());

    // Code 4.10, Fig. 4.10: matrix right-hand side, A 300 × 60, B 300 × 20, λ = 0 and 0.1.
    let a = rand_mat(300, 60, &mut r);
    let b = rand_mat(300, 20, &mut r);
    println!("\nMatrix system 300 × 60, 20 right-hand sides:");
    let mut fig = Figure::new(2, 1).panel_size(900, 330);
    for lambda in [0.0, 0.1] {
        let sol = sqrt_lasso(a.as_ref(), b.as_ref(), lambda, 1e-12)?;
        let xs: Vec<f64> = sol
            .x
            .col_iter()
            .flat_map(|c| c.iter().copied().collect::<Vec<_>>())
            .collect();
        println!(
            "  λ = {lambda}: residual {:.4}, nonzeros {} of {}",
            sol.residual_norm,
            nonzeros(&xs),
            xs.len()
        );
        fig = fig.panel(
            ImagePlot::new(sol.x.transpose().to_owned())
                .title(format!("X (20 × 60), λ = {lambda}"))
                .colormap(Colormap::RdBu)
                .symmetric(),
        );
    }
    let path = figure_path("overdetermined_matrix.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
