//! Section 1.7: optimal hard threshold (Gavish–Donoho).
//!
//! A rank-2 matrix plus Gaussian noise: the threshold separates the two true
//! singular values from the noise bulk, and truncating there denoises the matrix.
//!
//! Run: `cargo run -p ch01-svd --bin optimal_threshold`

use dds::Mat;
use dds::core::grid::arange;
use dds::core::linalg::relative_error;
use dds::decomp::{Svd, optimal_rank, optimal_threshold};
use dds::plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
use dds_examples::output_path;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;

fn main() -> anyhow::Result<()> {
    // Rank-2 ground truth X = U S Vᵀ built from smooth functions of t.
    let t = arange(-3.0, 3.0 + 1e-9, 0.01);
    let n = t.len();
    let u = Mat::from_fn(n, 2, |i, j| match j {
        0 => (17.0 * t[i]).cos() * (-t[i] * t[i]).exp(),
        _ => (11.0 * t[i]).sin(),
    });
    let v = Mat::from_fn(n, 2, |i, j| match j {
        0 => (5.0 * t[i]).sin() * (-t[i] * t[i]).exp(),
        _ => (13.0 * t[i]).cos(),
    });
    let s = [2.0, 0.5];
    let x = Mat::from_fn(n, n, |i, k| {
        (0..2).map(|j| u[(i, j)] * s[j] * v[(k, j)]).sum()
    });

    let sigma = 1.0;
    let mut rng = StdRng::seed_from_u64(1);
    let x_noisy = Mat::from_fn(n, n, |i, k| {
        x[(i, k)] + sigma * rng.sample::<f64, _>(StandardNormal)
    });

    let svd = Svd::new(x_noisy.as_ref())?;
    let tau = optimal_threshold(&svd.s, n, n, Some(sigma));
    let r = optimal_rank(&svd.s, n, n, Some(sigma));
    let x_clean = svd.reconstruct(r);
    println!("n = {n}, threshold τ = {tau:.2}, kept rank r = {r}");
    println!(
        "relative error, noisy:    {:.3}",
        relative_error(x.as_ref(), x_noisy.as_ref())
    );
    println!(
        "relative error, denoised: {:.3}",
        relative_error(x.as_ref(), x_clean.as_ref())
    );

    // Shared color scale from the true matrix (the noisy one saturates, which is fine).
    let c = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .fold(0.0f64, |m, (i, j)| m.max(x[(i, j)].abs()));

    let k: Vec<f64> = (1..=svd.len()).map(|i| i as f64).collect();
    let path = output_path("ch01", "optimal_threshold.png");
    Figure::new(2, 2)
        .panel_size(560, 460)
        .panel(
            ImagePlot::new(x)
                .title("True (rank 2)")
                .colormap(Colormap::RdBu)
                .range(-c, c),
        )
        .panel(
            ImagePlot::new(x_noisy)
                .title("Noisy")
                .colormap(Colormap::RdBu)
                .range(-c, c),
        )
        .panel(
            LinePlot::new()
                .title("Singular values")
                .x_label("k")
                .y_label("σ_k")
                .log_y(true)
                .series(Series::line(&k, &svd.s).label("noisy σ_k"))
                .series(Series::line(&[1.0, n as f64], &[tau, tau]).label("τ (optimal)")),
        )
        .panel(
            ImagePlot::new(x_clean)
                .title(format!("Truncated at r = {r}"))
                .colormap(Colormap::RdBu)
                .range(-c, c),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
