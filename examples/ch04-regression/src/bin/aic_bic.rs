//! Section 4.7 (Code 4.20): AIC and BIC select the order of an autoregressive model.
//!
//! The data come from Eq. 4.48, `x_n = −4 + 0.2 x_{n−1} + 0.5 x_{n−2} + N(0, 2)`,
//! with `T = 100` samples. AR(1), AR(2) and AR(3) models are fitted by conditional
//! maximum likelihood on the same 97 targets, and both criteria pick AR(2), the true
//! order, as in the book. As there, AIC barely separates AR(2) from AR(3); BIC's
//! `K ln n` penalty separates them more clearly.
//!
//! The book uses MATLAB's `arima`/`estimate` (exact likelihood over all 100 samples),
//! so its numbers (AIC 381.8, 358.2, 358.8) differ in detail. Pass `--trials N` to
//! repeat the experiment on N fresh series and count how often each criterion picks
//! each order.

use ch04_regression::{figure_path, randn, rng};
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::regression::{ArFit, ar_fit};

/// `T` samples of Eq. 4.48 after a burn-in, so the start-up transient is gone.
fn simulate(t_len: usize, seed: u64) -> Vec<f64> {
    let burn = 200;
    let e = randn(t_len + burn, &mut rng(seed));
    let mut y = vec![0.0; t_len + burn];
    for t in 2..y.len() {
        y[t] = -4.0 + 0.2 * y[t - 1] + 0.5 * y[t - 2] + 2f64.sqrt() * e[t];
    }
    y.split_off(burn)
}

fn main() -> anyhow::Result<()> {
    let trials: usize = std::env::args()
        .skip_while(|a| a != "--trials")
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0);

    let y = simulate(100, 123);
    println!("order   logL       AIC       BIC     c       φ");
    for p in 1..=3 {
        let fit = ar_fit(&y, p, 3)?;
        let phis: Vec<String> = fit.coef.iter().map(|c| format!("{c:+.3}")).collect();
        println!(
            "AR({p})  {:8.3}  {:8.3}  {:8.3}  {:+.3}  [{}]",
            fit.log_likelihood,
            fit.aic(),
            fit.bic(),
            fit.constant,
            phis.join(", ")
        );
    }

    if trials > 0 {
        let mut wins = [[0usize; 3]; 2];
        for seed in 0..trials as u64 {
            let y = simulate(100, 1000 + seed);
            let fits: Vec<_> = (1..=3)
                .map(|p| ar_fit(&y, p, 3))
                .collect::<Result<_, _>>()?;
            for (c, score) in [
                fits.iter().map(ArFit::aic).collect::<Vec<_>>(),
                fits.iter().map(ArFit::bic).collect(),
            ]
            .iter()
            .enumerate()
            {
                let best = (0..3)
                    .min_by(|&a, &b| score[a].total_cmp(&score[b]))
                    .expect("three models");
                wins[c][best] += 1;
            }
        }
        println!("\nOrder selected over {trials} series (AR(1), AR(2), AR(3)):");
        println!("  AIC {:?}\n  BIC {:?}", wins[0], wins[1]);
    }

    let t: Vec<f64> = (0..y.len()).map(|k| k as f64).collect();
    let path = figure_path("aic_bic_series.png");
    Figure::new(1, 1)
        .panel_size(900, 400)
        .panel(
            LinePlot::new()
                .title("AR(2) process of Eq. 4.48 (T = 100)")
                .x_label("n")
                .y_label("x_n")
                .series(Series::line(&t, &y).width(1))
                .series(Series::points(&t, &y).width(2)),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
