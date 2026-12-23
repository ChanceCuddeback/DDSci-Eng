//! Dynamic programming on a known MDP (2nd ed., Ch. 11): value iteration and
//! policy iteration on Russell & Norvig's 4 × 3 grid world.
//!
//! Prints the optimal values and policy, checks that both methods agree, and plots
//! how fast value iteration converges for several discount factors. For `γ < 1` the
//! Bellman backup is a γ-contraction, which guarantees convergence. The observed
//! rate is roughly `γ` times how slowly the optimal policy leaves the non-terminal
//! states, and the optimal policy itself changes with `γ`, so a smaller `γ` does
//! not always mean fewer sweeps (compare 0.5 and 0.9 in the plot).
//!
//! Run: `cargo run --release -p ch11-rl --bin gridworld_dp`

use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab_rl::gridworld::ARROWS;
use skeg_lab_rl::{Cell, GridWorld, policy_iteration, value_iteration};

fn main() -> anyhow::Result<()> {
    let world = GridWorld::russell_norvig();
    let mdp = world.to_mdp();
    println!(
        "Russell & Norvig 4 × 3 world: step reward {}, slip {}\n{}",
        world.step_reward,
        world.slip,
        world.render(|s| if s == world.start() { 'S' } else { '.' })
    );

    let vi = value_iteration(&mdp, 1.0, 1e-10, 10_000);
    let pi = policy_iteration(&mdp, 1.0, 1e-10, 10_000);
    println!(
        "Value iteration: {} sweeps. Policy iteration: {} improvement steps (policy changes {:?}).",
        vi.iterations, pi.iterations, pi.history
    );
    assert_eq!(vi.policy, pi.policy, "VI and PI disagree on the policy");

    println!("\nOptimal values V*(s), γ = 1 (terminals show their exit reward):");
    for r in 0..world.rows() {
        let row: Vec<String> = (0..world.cols())
            .map(|c| {
                let s = r * world.cols() + c;
                match world.cell(s) {
                    Cell::Wall => "  ####".to_string(),
                    Cell::Terminal(x) => format!("{x:>+6.2}"),
                    _ => format!("{:>6.3}", vi.values[s]),
                }
            })
            .collect();
        println!("  {}", row.join(" "));
    }
    println!("\nOptimal policy:");
    print!("{}", world.render(|s| ARROWS[vi.policy[s]]));

    // Convergence of value iteration for several discount factors.
    let mut plot = LinePlot::new()
        .title("Value iteration on the 4 × 3 world")
        .x_label("Sweep k")
        .y_label("max |V_k − V_{k−1}|")
        .log_y(true);
    for gamma in [0.5, 0.9, 0.99, 1.0] {
        let sol = value_iteration(&mdp, gamma, 1e-12, 10_000);
        let k: Vec<f64> = (1..=sol.history.len()).map(|i| i as f64).collect();
        // Drop exact zeros (possible at γ = 0.5), which a log axis cannot show.
        let (k, d): (Vec<f64>, Vec<f64>) = k
            .into_iter()
            .zip(sol.history)
            .filter(|&(_, d)| d > 0.0)
            .unzip();
        println!("γ = {gamma:<4}: {} sweeps to 1e-12", d.len());
        plot = plot.series(Series::line(&k, &d).label(format!("γ = {gamma}")));
    }

    let path = skeg_lab_examples::output_path("ch11", "gridworld_value_iteration.png");
    Figure::new(1, 1)
        .panel_size(700, 450)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
