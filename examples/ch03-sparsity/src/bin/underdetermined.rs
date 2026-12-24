//! Section 3.2: minimum-L1 versus minimum-L2 solutions of an underdetermined system
//! (Fig. 3.9).
//!
//! `y = Θ s` with 200 equations and 1000 unknowns has infinitely many solutions.
//! The pseudo-inverse picks the one of least energy, which spreads over every entry.
//! Basis pursuit picks the one of least L1 norm, which has at most 200 nonzeros.
//!
//! Run: `cargo run -p ch03-sparsity --bin underdetermined`

use ch03_sparsity::{figure_path, randn, randn_mat, rng};
use skeg_lab::core::linalg::pinv;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::sparse::{BpOptions, basis_pursuit};

/// Bar heights of a histogram with the notebook's bins: width 0.01 on [-0.105, 0.105).
fn histogram(v: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let edges: Vec<f64> = (0..=21).map(|k| -0.105 + 0.01 * f64::from(k)).collect();
    let centres = edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    let counts = edges
        .windows(2)
        .map(|w| v.iter().filter(|&&x| x >= w[0] && x < w[1]).count() as f64)
        .collect();
    (centres, counts)
}

fn main() -> anyhow::Result<()> {
    let (n, p) = (1000, 200);
    let mut r = rng(3);
    let theta = randn_mat(p, n, &mut r);
    let y = randn(p, &mut r);

    let l1 = basis_pursuit(theta.as_ref(), &y, 0.0, &BpOptions::default())?;
    let pinv_theta = pinv(theta.as_ref())?;
    let l2: Vec<f64> = (0..n)
        .map(|i| (0..p).map(|k| pinv_theta[(i, k)] * y[k]).sum())
        .collect();
    let nnz = |v: &[f64]| v.iter().filter(|x| x.abs() > 1e-9).count();
    let norm1 = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
    println!(
        "L1: {} nonzeros, ‖s‖₁ = {:.3} ({} interior-point iterations, certified {})",
        nnz(&l1.x),
        norm1(&l1.x),
        l1.iterations,
        l1.certified
    );
    println!("L2: {} nonzeros, ‖s‖₁ = {:.3}", nnz(&l2), norm1(&l2));

    let red = skeg_lab::plot::PALETTE[1];
    let (c1, h1) = histogram(&l1.x);
    let (c2, h2) = histogram(&l2);
    let top = h1.iter().chain(&h2).fold(0.0_f64, |a, &b| a.max(b));
    let fig = Figure::new(2, 2)
        .panel_size(600, 380)
        .panel(
            LinePlot::new()
                .title("Minimum L1 norm: sparse")
                .y_range(-0.2, 0.2)
                .series(Series::indexed(&l1.x).width(1)),
        )
        .panel(
            LinePlot::new()
                .title("Minimum L2 norm: dense")
                .y_range(-0.2, 0.2)
                .series(Series::indexed(&l2).width(1).color(red)),
        )
        .panel(
            LinePlot::new()
                .title("Histogram of s_L1")
                .y_range(0.0, 1.05 * top)
                .series(Series::bars(&c1, &h1)),
        )
        .panel(
            LinePlot::new()
                .title("Histogram of s_L2")
                .y_range(0.0, 1.05 * top)
                .series(Series::bars(&c2, &h2).color(red)),
        );
    let path = figure_path("underdetermined.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
