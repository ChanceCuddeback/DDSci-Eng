//! Section 9.2, Figs. 9.3 and 9.4: Hankel singular values of the book's random
//! 100-state, 2-input, 2-output discrete system, and its order-10 balanced
//! truncation and balanced POD models (`CH09_SEC02_2_BalancedTruncation`).
//!
//! Balanced truncation uses the exact Gramians (discrete Lyapunov equations);
//! BPOD uses only `5r + 1` direct and adjoint impulse-response snapshots, so
//! it balances *empirical* Gramians and may slightly miss the bounds of
//! Eq. 9.27, `σ_{r+1} < ‖G − G_r‖∞ ≤ 2 Σ_{j>r} σ_j`. Both errors are measured
//! here by sampling `σ_max(G(e^{iθ}) − G_r(e^{iθ}))` around the unit circle.
//!
//! Run: `cargo run -p ch09-balanced --bin balanced_truncation`

use std::f64::consts::PI;

use skeg_lab::control::{Discrete, bpod};
use skeg_lab::core::C64;
use skeg_lab::core::grid::linspace;
use skeg_lab::plot::{Figure, LinePlot, Series};

use ch09_balanced::{figure_path, impulse_grid, load_test_system, max_markov_error};

/// `max_θ σ_max(G(e^{iθ}) − G_r(e^{iθ}))` on a dense grid over `[0, π]`
/// (real systems are conjugate-symmetric).
fn hinf_error(full: &Discrete, reduced: &Discrete) -> anyhow::Result<f64> {
    let mut worst = 0.0_f64;
    for th in linspace(0.0, PI, 20_000) {
        let z = C64::new(th.cos(), th.sin());
        let e = full.eval(z) - reduced.eval(z);
        let sigma = e.singular_values().map_err(skeg_lab::Error::from)?;
        worst = worst.max(sigma.into_iter().fold(0.0, f64::max));
    }
    Ok(worst)
}

fn main() -> anyhow::Result<()> {
    let sys = load_test_system("testSys_ABCD.mat")?;
    let r = 10;
    println!(
        "full model: n = {}, q = {} inputs, p = {} outputs, max |pole| = {:.4}",
        sys.n_states(),
        sys.n_inputs(),
        sys.n_outputs(),
        sys.poles()?.iter().map(|z| z.norm()).fold(0.0, f64::max)
    );

    // Fig. 9.3
    let hsv = sys.hsvd()?;
    let total: f64 = hsv.iter().sum();
    let mut acc = 0.0;
    let cumulative: Vec<f64> = hsv
        .iter()
        .map(|s| {
            acc += s;
            acc / total
        })
        .collect();
    println!(
        "first {r} Hankel singular values hold {:.1}% of the total (book: 92.9%, for its own random draw)",
        100.0 * cumulative[r - 1]
    );
    let idx: Vec<f64> = (1..=hsv.len()).map(|k| k as f64).collect();
    let path = figure_path("fig9_3_hankel_singular_values");
    Figure::new(1, 2)
        .panel_size(600, 450)
        .panel(
            LinePlot::new()
                .title("Hankel singular values σr")
                .x_label("r")
                .log_y(true)
                .series(Series::line(&idx, &hsv))
                .series(Series::points(&idx, &hsv)),
        )
        .panel(
            LinePlot::new()
                .title("Cumulative energy (σ1 + … + σr) / (σ1 + … + σn)")
                .x_label("r")
                .y_range(0.0, 1.05)
                .series(Series::line(&idx, &cumulative))
                .series(Series::points(&idx, &cumulative)),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Balanced truncation and BPOD, r = 10.
    let (bt, _) = sys.balred(r)?;
    let bp = bpod(&sys, r, 5 * r + 1)?;
    let lower = hsv[r];
    let upper = 2.0 * hsv[r..].iter().sum::<f64>();
    println!(
        "\nEq. 9.27 bounds for r = {r}: σ_11 = {lower:.4} < ‖G − G_r‖∞ ≤ 2 Σ σ_j = {upper:.4}"
    );
    for (name, model) in [("balanced truncation", &bt), ("balanced POD", &bp.model)] {
        println!(
            "  {name:<20} ‖G − G_r‖∞ = {:.4}   max impulse error (60 steps) = {:.4}",
            hinf_error(&sys, model)?,
            max_markov_error(&sys.markov(60), &model.markov(60))
        );
    }
    println!(
        "BPOD Hankel singular values vs exact: {}",
        (0..4)
            .map(|k| format!("{:.4}/{:.4}", bp.hsv[k], hsv[k]))
            .collect::<Vec<_>>()
            .join(", ")
    );

    // Fig. 9.4
    let path = figure_path("fig9_4_balanced_truncation");
    impulse_grid(
        "Impulse responses: full model vs. r = 10 reduced models (Fig. 9.4)",
        &[
            ("Full model, n = 100", &sys),
            ("Balanced truncation, r = 10", &bt),
            ("Balanced POD, r = 10", &bp.model),
        ],
        60,
    )
    .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
