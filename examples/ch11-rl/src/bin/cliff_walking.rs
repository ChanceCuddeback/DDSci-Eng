//! On-policy vs off-policy TD control (2nd ed., Ch. 11): SARSA and Q-learning on
//! Sutton & Barto's cliff walk (Example 6.6, Fig. 6.4), plus Monte Carlo control.
//!
//! With ε = 0.1 exploration, Q-learning learns the optimal path along the cliff
//! edge but keeps falling off while exploring; SARSA accounts for its own
//! exploration and learns the longer, safer path, so it earns more per episode.
//!
//! Monte Carlo control learns nothing until an episode ends, and early episodes
//! wander for hundreds of steps (they are truncated at 1000). Even averaged over
//! 50 runs it only climbs above −100 after about 400 episodes and is still far
//! behind the TD methods at 500; a single run's greedy policy may still loop.
//! High variance is the price of not bootstrapping.
//!
//! Run: `cargo run --release -p ch11-rl --bin cliff_walking`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab_rl::{
    GridWorld, TabularConfig, Training, monte_carlo_control, q_learning, rollout, sarsa,
};

const RUNS: usize = 50;
const SMOOTH: usize = 10;

type Learner = fn(&mut GridWorld, &TabularConfig, &mut StdRng) -> Training;

/// Mean return per episode over `RUNS` independent seeds, and the last run.
fn averaged(learner: Learner, cfg: &TabularConfig) -> (Vec<f64>, Training) {
    let mut mean = vec![0.0; cfg.episodes];
    let mut last = None;
    for run in 0..RUNS {
        let mut rng = StdRng::seed_from_u64(run as u64);
        let t = learner(&mut GridWorld::cliff_walking(), cfg, &mut rng);
        for (m, r) in mean.iter_mut().zip(&t.returns) {
            *m += r / RUNS as f64;
        }
        last = Some(t);
    }
    (mean, last.expect("RUNS > 0"))
}

/// Trailing moving average over `w` episodes.
fn smooth(x: &[f64], w: usize) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            let s = &x[i.saturating_sub(w - 1)..=i];
            s.iter().sum::<f64>() / s.len() as f64
        })
        .collect()
}

fn main() -> anyhow::Result<()> {
    let cfg = TabularConfig::default(); // 500 episodes, α = 0.1, γ = 1, ε = 0.1
    let mc_cfg = TabularConfig { alpha: 0.05, ..cfg };
    let learners: [(&str, Learner, &TabularConfig); 3] = [
        ("SARSA", sarsa, &cfg),
        ("Q-learning", q_learning, &cfg),
        ("Monte Carlo", monte_carlo_control, &mc_cfg),
    ];

    let episodes: Vec<f64> = (1..=cfg.episodes).map(|k| k as f64).collect();
    let mut plot = LinePlot::new()
        .title(format!(
            "Cliff walking, ε = {} (mean of {RUNS} runs, {SMOOTH}-episode smoothing)",
            cfg.epsilon
        ))
        .x_label("Episode")
        .y_label("Sum of rewards during episode")
        .y_range(-100.0, 0.0);

    let mut world = GridWorld::cliff_walking();
    for (name, learner, c) in learners {
        let (mean, last) = averaged(learner, c);
        let tail = &mean[100..];
        println!(
            "{name:<11} mean online return, episodes 101–500: {:>7.1}",
            tail.iter().sum::<f64>() / tail.len() as f64
        );

        // The greedy path the last run learned.
        let policy = last.q.greedy_policy();
        let mut rng = StdRng::seed_from_u64(0);
        let (path, ret) = rollout(&mut world, &policy, &mut rng);
        let on_path = |s: usize| path.contains(&s);
        println!(
            "  greedy path: {} steps, return {ret}\n{}",
            path.len() - 1,
            world.render(|s| if on_path(s) { '*' } else { '.' })
        );
        plot = plot.series(Series::line(&episodes, &smooth(&mean, SMOOTH)).label(name));
    }

    let path = skeg_lab_examples::output_path("ch11", "cliff_walking.png");
    Figure::new(1, 1)
        .panel_size(800, 450)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
