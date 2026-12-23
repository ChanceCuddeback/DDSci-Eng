//! Policy gradients find stochastic policies (2nd ed., Ch. 11): REINFORCE with and
//! without a baseline on Sutton & Barto's short corridor (Example 13.1, Figs.
//! 13.1–13.2).
//!
//! The agent cannot tell the corridor's cells apart and the middle cell reverses
//! the actions, so every deterministic policy loops forever. The best ε-greedy
//! policy (ε = 0.1) is stuck near −44, while a softmax policy can move right with
//! the optimal probability `2 − √2` and earn −11.6. A learned baseline lets
//! REINFORCE take much larger steps without its variance blowing up.
//!
//! The α = 2⁻¹² curve plateaus near −32 because 2 of the 100 runs overshoot into
//! a deterministic policy (P(right) → 0 or 1). There every episode hits the
//! 1000-step cap, and the softmax score `∇ ln π` vanishes, so those runs never
//! recover: large steps without a baseline are a gamble.
//!
//! Run: `cargo run --release -p ch11-rl --bin short_corridor`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab_rl::corridor::RIGHT;
use skeg_lab_rl::{ReinforceConfig, ShortCorridor, SoftmaxPolicy, reinforce};

const RUNS: usize = 100;
const EPISODES: usize = 1000;

/// Aliased features: `x(s, right) = [1, 0]`, `x(s, left) = [0, 1]` in every cell.
fn features(_obs: &[f64], a: usize, out: &mut [f64]) {
    out.fill(0.0);
    out[usize::from(a != RIGHT)] = 1.0;
}

/// Mean return per episode over `RUNS` seeds, and the mean final P(right).
fn averaged(cfg: &ReinforceConfig) -> (Vec<f64>, f64) {
    let mut mean = vec![0.0; cfg.episodes];
    let mut p_final = 0.0;
    for run in 0..RUNS {
        // Start nearly deterministic, like the book: P(right) = 0.05.
        let mut policy = SoftmaxPolicy::new(vec![(0.05f64 / 0.95).ln(), 0.0], 2, features);
        let mut rng = StdRng::seed_from_u64(run as u64);
        let returns = reinforce(&mut ShortCorridor::default(), &mut policy, cfg, &mut rng);
        for (m, r) in mean.iter_mut().zip(returns) {
            *m += r / RUNS as f64;
        }
        p_final += policy.probs(&[1.0])[RIGHT] / RUNS as f64;
    }
    (mean, p_final)
}

fn main() -> anyhow::Result<()> {
    let v_star = ShortCorridor::expected_return(ShortCorridor::OPTIMAL_P_RIGHT);
    let eps_greedy = ShortCorridor::expected_return(0.95); // ε = 0.1, greedy = right
    println!(
        "Optimal stochastic policy: P(right) = {:.3}, return {v_star:.2}",
        ShortCorridor::OPTIMAL_P_RIGHT
    );
    println!("Best ε-greedy policy (ε = 0.1): return {eps_greedy:.2}\n");

    let runs = [
        ("REINFORCE, α = 2⁻¹³", 2f64.powi(-13), None),
        ("REINFORCE, α = 2⁻¹²", 2f64.powi(-12), None),
        (
            "with baseline, α_θ = 2⁻⁹, α_w = 2⁻⁶",
            2f64.powi(-9),
            Some(2f64.powi(-6)),
        ),
    ];
    let episodes: Vec<f64> = (1..=EPISODES).map(|k| k as f64).collect();
    let mut plot = LinePlot::new()
        .title(format!("Short corridor: REINFORCE (mean of {RUNS} runs)"))
        .x_label("Episode")
        .y_label("Total reward per episode")
        .y_range(-90.0, -10.0)
        .series(
            Series::line(&[1.0, EPISODES as f64], &[v_star, v_star])
                .dashed()
                .label("optimal stochastic policy"),
        )
        .series(
            Series::line(&[1.0, EPISODES as f64], &[eps_greedy, eps_greedy])
                .dashed()
                .label("best ε-greedy (ε = 0.1)"),
        );
    for (name, alpha, baseline_alpha) in runs {
        let cfg = ReinforceConfig {
            episodes: EPISODES,
            alpha,
            gamma: 1.0,
            baseline_alpha,
        };
        let (mean, p) = averaged(&cfg);
        let tail = &mean[EPISODES - 100..];
        println!(
            "{name:<38} last 100 episodes: {:>7.2}   final P(right) = {p:.3}",
            tail.iter().sum::<f64>() / 100.0
        );
        plot = plot.series(Series::line(&episodes, &mean).label(name));
    }

    let path = skeg_lab_examples::output_path("ch11", "short_corridor.png");
    Figure::new(1, 1)
        .panel_size(800, 450)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
