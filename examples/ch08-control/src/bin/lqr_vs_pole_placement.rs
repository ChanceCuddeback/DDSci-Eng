//! Section 8.7, Fig. 8.14: LQR versus 100 random pole placements.
//!
//! Each placement puts all four closed-loop eigenvalues uniformly in [−3.5, −0.5].
//! Every controller is run on the nonlinear system, accumulating the LQR cost
//! `J(t) = ∫ (x − w_r)ᵀ Q (x − w_r) + R u² dt`. LQR (bold) minimizes it by design.
//!
//! Run: `cargo run -p ch08-control --bin lqr_vs_pole_placement [-- --exact]`

use std::f64::consts::PI;

use rand::RngExt;
use skeg_lab::Mat;
use skeg_lab::control::{lqr, place};
use skeg_lab::core::C64;
use skeg_lab::core::linalg::diag;
use skeg_lab::dynamics::rk4_controlled;
use skeg_lab::plot::colormap::lighten;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};

use ch08_control::{STATE_LABELS, cart, every, feedback, figure_path, linear_model, rng, upright};

const DT: f64 = 0.001;
const STEPS: usize = 10_000;
const THIN: usize = 50;

struct Run {
    t: Vec<f64>,
    states: [Vec<f64>; 4],
    cost: Vec<f64>,
}

/// Simulate the nonlinear closed loop with gain `k` and accumulate the cost.
fn simulate(k: &Mat, q: &Mat, r: f64) -> Option<Run> {
    let x0 = [-1.0, 0.0, PI + 0.1, 0.0];
    let wr = upright(1.0);
    let traj = rk4_controlled(&cart(), &x0, DT, STEPS, |_, x| vec![feedback(k, x, &wr)]);
    if traj
        .x
        .iter()
        .flatten()
        .any(|v| !v.is_finite() || v.abs() > 1e3)
    {
        return None; // diverged: linear placement does not guarantee nonlinear stability
    }
    let mut cost = Vec::with_capacity(traj.x.len());
    let mut acc = 0.0;
    let mut prev = 0.0;
    for (i, x) in traj.x.iter().enumerate() {
        let e: Vec<f64> = (0..4).map(|j| x[j] - wr[j]).collect();
        let u = feedback(k, x, &wr);
        let quad: f64 = (0..4)
            .flat_map(|i| (0..4).map(move |j| (i, j)))
            .map(|(i, j)| e[i] * q[(i, j)] * e[j])
            .sum();
        let integrand = quad + r * u * u;
        if i > 0 {
            acc += 0.5 * (prev + integrand) * DT; // trapezoid rule
        }
        prev = integrand;
        cost.push(acc);
    }
    let states = std::array::from_fn(|i| every(&traj.component(i), THIN));
    Some(Run {
        t: every(&traj.t, THIN),
        states,
        cost: every(&cost, THIN),
    })
}

fn main() -> anyhow::Result<()> {
    let (a, b) = linear_model(true);
    let q = Mat::identity(4, 4);
    let r = 1e-4;
    let k_lqr = lqr(a.as_ref(), b.as_ref(), q.as_ref(), diag(&[r]).as_ref())?.k;
    let lqr_run = simulate(&k_lqr, &q, r).expect("LQR run diverged");

    let mut rng = rng(8);
    let mut runs = Vec::new();
    let mut diverged = 0;
    for _ in 0..100 {
        let poles: Vec<C64> = (0..4)
            .map(|_| C64::new(-0.5 - 3.0 * rng.random::<f64>(), 0.0))
            .collect();
        let k = place(a.as_ref(), b.as_ref(), &poles)?;
        match simulate(&k, &q, r) {
            Some(run) => runs.push(run),
            None => diverged += 1,
        }
    }
    let final_costs: Vec<f64> = runs.iter().map(|r| *r.cost.last().unwrap()).collect();
    let best_placed = final_costs.iter().copied().fold(f64::INFINITY, f64::min);
    println!("LQR cost J(10) = {:.2}", lqr_run.cost.last().unwrap());
    println!(
        "Pole placement: best J(10) = {best_placed:.2} over {} stable runs ({diverged} diverged)",
        runs.len()
    );

    let mut states = LinePlot::new()
        .title("States: pole placement (thin), LQR (bold)")
        .x_label("Time")
        .y_label("State");
    let mut costs = LinePlot::new()
        .title("Cost J(t)")
        .x_label("Time")
        .y_label("Cost")
        .log_y(true);
    for run in &runs {
        for (i, s) in run.states.iter().enumerate() {
            states = states.series(
                Series::line(&run.t, s)
                    .color(lighten(PALETTE[i], 0.75))
                    .width(1),
            );
        }
        costs = costs.series(
            Series::line(&run.t[1..], &run.cost[1..])
                .color(lighten(PALETTE[0], 0.7))
                .width(1),
        );
    }
    for (i, s) in lqr_run.states.iter().enumerate() {
        states = states.series(
            Series::line(&lqr_run.t, s)
                .color(PALETTE[i])
                .width(3)
                .label(STATE_LABELS[i]),
        );
    }
    costs = costs.series(
        Series::line(&lqr_run.t[1..], &lqr_run.cost[1..])
            .color(PALETTE[1])
            .width(3)
            .label("LQR"),
    );

    let path = figure_path("lqr_vs_pole_placement");
    Figure::new(1, 2)
        .panel_size(700, 520)
        .panel(states)
        .panel(costs)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
