//! Multi-step TD prediction on the 19-state random walk (2nd ed., Ch. 11;
//! Sutton & Barto Figs. 7.2, 12.3 and 12.6).
//!
//! Each curve is the RMS error of the value estimates, averaged over the first
//! 10 episodes and 100 runs, as a function of the step size α:
//!
//! * **n-step TD**: intermediate `n` beats both one-step TD (`n = 1`) and Monte
//!   Carlo (`n` large).
//! * **offline λ-return** (forward view): the same trade-off, parameterized by `λ`.
//! * **online TD(λ)** (backward view, accumulating traces): nearly the same
//!   curves without waiting for the episode to end, but it becomes unstable at
//!   large α when `λ` is large.
//!
//! Run: `cargo run --release -p ch11-rl --bin random_walk_td`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab::plot::{Colormap, Figure, LinePlot, Series};
use skeg_lab_rl::{RandomWalk, Trace, lambda_return_offline, n_step_td, td_lambda};

const RUNS: u64 = 100;
const EPISODES: usize = 10;
/// Errors above this are left off the plot (as in the book).
const Y_MAX: f64 = 0.55;

/// Mean RMS error over the first `EPISODES` episodes of `RUNS` runs.
fn mean_rms(mut learn: impl FnMut(&mut RandomWalk, &mut [f64], &mut StdRng)) -> f64 {
    let mut total = 0.0;
    for run in 0..RUNS {
        let mut env = RandomWalk::nineteen();
        let mut v = vec![0.0; env.len() + 2];
        let mut rng = StdRng::seed_from_u64(run);
        for _ in 0..EPISODES {
            learn(&mut env, &mut v, &mut rng);
            total += env.rms_error(&v);
        }
    }
    total / (RUNS as f64 * EPISODES as f64)
}

/// One curve: α from 0 to 1, dropping points whose error leaves the plot. `rank`
/// in [0, 1] orders the curves of a panel by their parameter (dark → light).
fn sweep(label: String, rank: f64, mut err_at: impl FnMut(f64) -> f64) -> (Series, f64, f64) {
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    let (mut best, mut best_alpha) = (f64::INFINITY, 0.0);
    // Finer steps at small α, where the long-horizon methods have their minima.
    let alphas = [0.01, 0.02, 0.03, 0.04]
        .into_iter()
        .chain((1..=20).map(|i| f64::from(i) * 0.05));
    for alpha in alphas {
        let e = err_at(alpha);
        if e < best {
            (best, best_alpha) = (e, alpha);
        }
        if e > Y_MAX {
            break;
        }
        xs.push(alpha);
        ys.push(e);
    }
    let color = Colormap::Viridis.color(0.85 * rank);
    (
        Series::line(&xs, &ys).label(label).color(color),
        best,
        best_alpha,
    )
}

fn panel(title: &str, x_label: &str) -> LinePlot {
    LinePlot::new()
        .title(title)
        .x_label(x_label)
        .y_label("RMS error, first 10 episodes")
        .x_range(0.0, 1.0)
        .y_range(0.25, Y_MAX)
}

fn main() -> anyhow::Result<()> {
    let mut n_plot = panel("n-step TD (Fig. 7.2)", "α");
    println!("Best (lowest) error per method:");
    let ns = [1, 2, 4, 8, 16, 32, 64, 256];
    for (i, &n) in ns.iter().enumerate() {
        let rank = i as f64 / (ns.len() - 1) as f64;
        let (series, best, a) = sweep(format!("n = {n}"), rank, |alpha| {
            mean_rms(|env, v, rng| n_step_td(env, v, |_| 0, n, alpha, 1.0, rng))
        });
        println!("  n-step TD, n = {n:<4}  {best:.3} at α = {a:.2}");
        n_plot = n_plot.series(series);
    }

    let lambdas = [0.0, 0.4, 0.8, 0.9, 0.95, 0.975, 0.99, 1.0];
    let mut fwd_plot = panel("Offline λ-return (Fig. 12.3)", "α");
    let mut bwd_plot = panel("Online TD(λ) (Fig. 12.6)", "α");
    for (i, &lambda) in lambdas.iter().enumerate() {
        let rank = i as f64 / (lambdas.len() - 1) as f64;
        let (series, best, a) = sweep(format!("λ = {lambda}"), rank, |alpha| {
            mean_rms(|env, v, rng| lambda_return_offline(env, v, |_| 0, lambda, alpha, 1.0, rng))
        });
        println!("  λ-return,  λ = {lambda:<5}  {best:.3} at α = {a:.2}");
        fwd_plot = fwd_plot.series(series);

        let (series, best, a) = sweep(format!("λ = {lambda}"), rank, |alpha| {
            mean_rms(|env, v, rng| {
                td_lambda(
                    env,
                    v,
                    |_| 0,
                    lambda,
                    alpha,
                    1.0,
                    Trace::Accumulating,
                    true,
                    rng,
                );
            })
        });
        println!("  TD(λ),     λ = {lambda:<5}  {best:.3} at α = {a:.2}");
        bwd_plot = bwd_plot.series(series);
    }

    let path = skeg_lab_examples::output_path("ch11", "random_walk_td.png");
    Figure::new(1, 3)
        .panel_size(520, 420)
        .panel(n_plot)
        .panel(fwd_plot)
        .panel(bwd_plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
