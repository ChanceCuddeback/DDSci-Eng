//! Multi-step control on a sparse-reward maze (2nd ed., Ch. 11; Sutton & Barto
//! Fig. 7.4 and §12.7): one-step SARSA vs n-step SARSA vs SARSA(λ).
//!
//! The only reward is +1 at the goal. After the first episode, one-step SARSA has
//! raised the value of just the last state–action pair before the goal; n-step
//! SARSA raises the last `n`, and SARSA(λ) every pair on the path, with weights
//! decaying by `γλ` per step back. The extra credit assignment shows up as
//! shorter episodes early in learning.
//!
//! The price is variance. A multi-step target credits an action with whatever
//! rewards followed it on the exploring trajectory, so at this fairly large step
//! size (α = 0.4) some runs end with overestimated values for actions that make
//! no progress: their purely greedy policy pushes into a wall or cycles between
//! two cells forever. The ε-greedy behavior escapes such loops, which is why the
//! episode lengths still look fine; the greedy-policy check below reveals them.
//! Late episodes are also slightly longer than one-step SARSA's for the same reason.
//!
//! Run: `cargo run --release -p ch11-rl --bin maze_traces`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab_rl::{
    GridWorld, TabularConfig, Trace, Training, n_step_sarsa, rollout, sarsa, sarsa_lambda,
};

const RUNS: u64 = 50;
const EPISODES: usize = 50;

type Learner = Box<dyn Fn(&mut GridWorld, &TabularConfig, &mut StdRng) -> Training>;

fn main() -> anyhow::Result<()> {
    let cfg = TabularConfig {
        episodes: EPISODES,
        alpha: 0.4,
        gamma: 0.95,
        epsilon: 0.1,
        q_init: 0.0,
    };
    let learners: Vec<(&str, Learner)> = vec![
        ("one-step SARSA", Box::new(sarsa)),
        ("4-step SARSA", Box::new(|e, c, r| n_step_sarsa(e, c, 4, r))),
        (
            "16-step SARSA",
            Box::new(|e, c, r| n_step_sarsa(e, c, 16, r)),
        ),
        (
            "SARSA(λ = 0.9)",
            Box::new(|e, c, r| sarsa_lambda(e, c, 0.9, Trace::Replacing, r)),
        ),
    ];

    let world = GridWorld::dyna_maze();
    println!(
        "Maze (S start, + goal):\n{}",
        world.render(|s| if s == world.start() { 'S' } else { '.' })
    );

    // Credit assignment after a single episode (same seed, so the same first walk
    // for every method until their updates start to differ).
    println!("States whose action values rose by more than 0.001 in the first episode (*):");
    for (name, learn) in &learners {
        let one = TabularConfig { episodes: 1, ..cfg };
        let t = learn(
            &mut GridWorld::dyna_maze(),
            &one,
            &mut StdRng::seed_from_u64(7),
        );
        let touched = |s: usize| t.q.row(s).iter().any(|&v| v > 1e-3);
        let count = (0..t.q.num_states()).filter(|&s| touched(s)).count();
        println!(
            "{name} ({count} states, first episode {} steps)\n{}",
            t.lengths[0],
            world.render(|s| if touched(s) { '*' } else { '.' })
        );
    }

    let episodes: Vec<f64> = (1..=EPISODES).map(|k| k as f64).collect();
    let mut plot = LinePlot::new()
        .title(format!(
            "Steps per episode on the maze (mean of {RUNS} runs)"
        ))
        .x_label("Episode")
        .y_label("Steps to reach the goal")
        .log_y(true);
    println!("Mean steps per episode (shortest path is 14):");
    for (name, learn) in &learners {
        let mut mean = vec![0.0; EPISODES];
        let mut reaches_goal = 0;
        for run in 0..RUNS {
            let mut env = GridWorld::dyna_maze();
            let mut rng = StdRng::seed_from_u64(run);
            let t = learn(&mut env, &cfg, &mut rng);
            for (m, &len) in mean.iter_mut().zip(&t.lengths) {
                *m += len as f64 / RUNS as f64;
            }
            let (path, _) = rollout(&mut env, &t.q.greedy_policy(), &mut rng);
            // The greedy policy reaches the goal unless it loops until the step cap.
            reaches_goal += usize::from(path.len() - 1 < env.max_steps);
        }
        println!(
            "  {name:<15} episodes 1–10: {:>7.1}   41–50: {:>5.1}   greedy policy reaches goal: {reaches_goal}/{RUNS}",
            mean[..10].iter().sum::<f64>() / 10.0,
            mean[40..].iter().sum::<f64>() / 10.0
        );
        plot = plot.series(Series::line(&episodes, &mean).label(*name));
    }

    let path = skeg_lab_examples::output_path("ch11", "maze_traces.png");
    Figure::new(1, 1)
        .panel_size(800, 450)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
