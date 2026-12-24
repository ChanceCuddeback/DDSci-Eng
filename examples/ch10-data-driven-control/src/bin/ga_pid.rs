//! Tune PID gains with a genetic algorithm (Sec. 10.2, Codes 10.1–10.3,
//! Figs. 10.11–10.15).
//!
//! Plant `G(s) = 1/(s(s² + s + 1))`, controller
//! `K(s) = KP + KI/s + KD s/(1 + 0.001 s)`, cost
//! `J = ∫₀²⁰ Q (1 − y)² + R u² dt` for a unit step with `Q = 1`, `R = 0.001`.
//! The GA runs 10 generations of 25 individuals, as in Code 10.2.
//!
//! The book uses MATLAB's `ga` (real-valued, gains constrained to be
//! nonnegative); this is the binary-coded GA of Figs. 10.6–10.7 with each gain
//! in `[0, 2]` on 16 bits, so the individual runs differ from the book's while
//! the behavior is the same. The best gains are compared with a Nelder–Mead
//! optimum from `py/ch10_reference.py`, when that has been run.
//!
//! `cargo run -p ch10-data-driven-control --bin ga_pid [-- --seed N]`

use anyhow::Result;
use ch10_data_driven_control::{PidResponse, figure_path, pid_cost, pid_response, red_to_blue};
use rand::SeedableRng;
use rand::rngs::StdRng;
use skeg_lab::mlc::{GaOptions, GaResult, genetic_algorithm};
use skeg_lab::plot::{Figure, LinePlot, Series, plotters::style::RGBColor};

const BOUNDS: [(f64, f64); 3] = [(0.0, 2.0), (0.0, 2.0), (0.0, 2.0)];
/// Output range drawn in the response plots; unstable responses are cut
/// where they leave it.
const Y_RANGE: (f64, f64) = (-1.0, 3.0);

fn seed() -> u64 {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
}

/// `frac` of generation `g` of `n` along the red-to-blue ramp.
#[expect(clippy::cast_precision_loss, reason = "a handful of generations")]
fn generation_color(g: usize, n: usize) -> RGBColor {
    red_to_blue(g as f64 / (n - 1).max(1) as f64)
}

/// Every 10th sample, cut where `y` first leaves `Y_RANGE`.
fn visible(r: &PidResponse, values: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let end =
        r.y.iter()
            .position(|y| !(Y_RANGE.0..=Y_RANGE.1).contains(y))
            .unwrap_or(r.y.len());
    (
        r.t[..end].iter().step_by(10).copied().collect(),
        values[..end].iter().step_by(10).copied().collect(),
    )
}

fn responses_plot(title: &str, gains: &[Vec<f64>], color: RGBColor) -> Result<LinePlot> {
    let mut plot = LinePlot::new()
        .title(title)
        .x_label("t")
        .y_label("y")
        .x_range(0.0, 20.0)
        .y_range(Y_RANGE.0, Y_RANGE.1);
    let mut unstable = 0;
    for g in gains {
        let r = pid_response(g)?;
        if !r.total_cost().is_finite() || r.y.iter().any(|y| !(Y_RANGE.0..=Y_RANGE.1).contains(y)) {
            unstable += 1;
        }
        let (t, y) = visible(&r, &r.y);
        plot = plot.series(Series::line(&t, &y).color(color).width(1));
    }
    println!(
        "  {title}: {unstable} of {} responses leave y ∈ [{}, {}]",
        gains.len(),
        Y_RANGE.0,
        Y_RANGE.1
    );
    Ok(plot)
}

fn cost_plot(res: &GaResult) -> LinePlot {
    let n = res.generations.len();
    let mut plot = LinePlot::new()
        .title("Cost across generations (Fig. 10.11)")
        .x_label("generation")
        .y_label("J")
        .log_y(true);
    let mut best_x = Vec::new();
    let mut best_y = Vec::new();
    for (g, generation) in res.generations.iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "a handful of generations")]
        let x = g as f64;
        let costs: Vec<f64> = generation
            .costs
            .iter()
            .copied()
            .filter(|c| c.is_finite())
            .collect();
        plot = plot
            .series(Series::points(&vec![x; costs.len()], &costs).color(generation_color(g, n)));
        best_x.push(x);
        best_y.push(generation.costs[0]);
    }
    plot.series(
        Series::line(&best_x, &best_y)
            .color(RGBColor(0, 0, 0))
            .width(2)
            .label("best"),
    )
}

fn gains_plots(res: &GaResult, best: &[f64]) -> Vec<LinePlot> {
    let n = res.generations.len();
    let names = ["KP", "KI", "KD"];
    [(0, 1), (0, 2), (1, 2)]
        .into_iter()
        .enumerate()
        .map(|(k, (a, b))| {
            let mut plot = LinePlot::new()
                .x_label(names[a])
                .y_label(names[b])
                .x_range(BOUNDS[a].0, BOUNDS[a].1)
                .y_range(BOUNDS[b].0, BOUNDS[b].1);
            if k == 0 {
                plot = plot.title("PID gains by generation, red to blue (Fig. 10.12)");
            }
            for (g, generation) in res.generations.iter().enumerate() {
                let x: Vec<f64> = generation.params.iter().map(|p| p[a]).collect();
                let y: Vec<f64> = generation.params.iter().map(|p| p[b]).collect();
                plot = plot.series(Series::points(&x, &y).color(generation_color(g, n)));
            }
            plot.series(
                Series::points(&[best[a]], &[best[b]])
                    .color(RGBColor(0, 0, 0))
                    .width(6)
                    .label("best"),
            )
        })
        .collect()
}

fn best_per_generation(res: &GaResult) -> Result<[LinePlot; 3]> {
    let n = res.generations.len();
    let mut y_plot = LinePlot::new()
        .title("Best controller of each generation (Fig. 10.15)")
        .y_label("y")
        .x_range(0.0, 20.0);
    let mut u_plot = LinePlot::new()
        .y_label("u")
        .x_range(0.0, 20.0)
        .y_range(-2.0, 4.0);
    let mut j_plot = LinePlot::new().x_label("t").y_label("J").x_range(0.0, 20.0);
    for (g, generation) in res.generations.iter().enumerate() {
        let r = pid_response(&generation.params[0])?;
        let c = generation_color(g, n);
        let (t, y) = visible(&r, &r.y);
        let (_, u) = visible(&r, &r.u);
        let (_, j) = visible(&r, &r.cost);
        y_plot = y_plot.series(Series::line(&t, &y).color(c).width(1));
        u_plot = u_plot.series(Series::line(&t, &u).color(c).width(1));
        j_plot = j_plot.series(Series::line(&t, &j).color(c).width(1));
    }
    Ok([y_plot, u_plot, j_plot])
}

fn save(fig: &Figure, name: &str) -> Result<()> {
    let path = figure_path(name);
    fig.save(&path)?;
    println!("  wrote {}", path.display());
    Ok(())
}

fn main() -> Result<()> {
    let seed = seed();
    let opts = GaOptions::default();
    println!(
        "GA: {} individuals × {} generations, gains in [0, 2] on {} bits, seed {seed}",
        opts.population, opts.generations, opts.bits
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let res = skeg_lab_examples::timed("GA", || {
        genetic_algorithm(pid_cost, &BOUNDS, &opts, &mut rng)
    })?;
    println!("  {} cost evaluations", res.evaluations);
    for (g, generation) in res.generations.iter().enumerate() {
        let (p, j) = generation.best();
        let failed = generation.costs.iter().filter(|c| !c.is_finite()).count();
        println!(
            "  generation {g:2}: best J = {j:.4} at KP = {:.3}, KI = {:.3}, KD = {:.3}; {failed} unstable",
            p[0], p[1], p[2]
        );
    }
    let (best, best_j) = res.best();
    let best = best.to_vec();
    let reference =
        skeg_lab_examples::workspace_root().join("output/reference/ch10_pid_optimum.npy");
    if reference.exists() {
        let opt = skeg_lab_examples::reference_array("ch10_pid_optimum").1;
        println!(
            "Nelder–Mead optimum (python): J = {:.4} at KP = {:.3}, KI = {:.4}, KD = {:.3}; GA is {:.2}% above",
            opt[3],
            opt[0],
            opt[1],
            opt[2],
            100.0 * (best_j / opt[3] - 1.0)
        );
    }

    save(
        &Figure::new(1, 1)
            .panel_size(800, 450)
            .panel(cost_plot(&res)),
        "fig10_11_ga_cost",
    )?;
    let mut fig = Figure::new(1, 3).panel_size(420, 400);
    for p in gains_plots(&res, &best) {
        fig = fig.panel(p);
    }
    save(&fig, "fig10_12_ga_gains")?;
    let first = &res.generations[0].params;
    let last = &res.generations[res.generations.len() - 1].params;
    save(
        &Figure::new(1, 1).panel_size(800, 450).panel(responses_plot(
            "First generation (Fig. 10.13)",
            first,
            red_to_blue(0.0),
        )?),
        "fig10_13_ga_first_generation",
    )?;
    save(
        &Figure::new(1, 1).panel_size(800, 450).panel(responses_plot(
            "Last generation (Fig. 10.14)",
            last,
            red_to_blue(1.0),
        )?),
        "fig10_14_ga_last_generation",
    )?;
    let mut fig = Figure::new(3, 1).panel_size(800, 260);
    for p in best_per_generation(&res)? {
        fig = fig.panel(p);
    }
    save(&fig, "fig10_15_ga_best_per_generation")?;
    Ok(())
}
