//! Global nonlinear otimal control from the HJB equation vs local LQR
//! (2nd ed., Ch. 11): torque-limited pendulum swing-up.
//!
//! The pendulum (θ = 0 down, θ = π up) has at most `U_MAX` = 3 N·m of torque,
//! less than the `mgl ≈ 9.8 N·m` needed to lift it directly, so reaching the top
//! takes several pumping swings. LQR, designed on the linearization at the top
//! and clipped to the torque limit, only works close to upright. Solving the HJB
//! equation on the whole `(θ, θ̇)` state space (`skeg_lab_rl::hjb`) gives a global
//! feedback law that pumps energy, swings up and balances: the bang-bang policy
//! map shows the switching curves that do it.
//!
//! Near the top, LQR is as good as the grid solution or slightly better: costs
//! there are tiny, so interpolation error dominates, and the 0.3 N·m control
//! steps are coarse next to LQR's continuous law (they also make the balanced
//! HJB torque chatter between 0 and 0.3). From hanging down, clipped LQR just
//! pushes one way forever, while the HJB policy swings up in about 5 s at a cost
//! within a few percent of its own prediction `V(x₀)`.
//!
//! This is dynamic programming with a known model on a 151 × 151 grid. Grids
//! scale exponentially with state dimension, which is why RL replaces the table
//! with a function approximator learned from samples.
//!
//! Run: `cargo run --release -p ch11-rl --bin hjb_pendulum`

use std::f64::consts::{PI, TAU};

use skeg_lab::Mat;
use skeg_lab::control::lqr;
use skeg_lab::dynamics::rk4_step;
use skeg_lab::dynamics::systems::Pendulum;
use skeg_lab::plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
use skeg_lab_rl::{Axis, Grid2, HjbConfig, solve_hjb};

const U_MAX: f64 = 3.0;
const OMEGA_MAX: f64 = 10.0;
const RHO: f64 = 0.2;
const DT: f64 = 0.05;
const T_SIM: f64 = 12.0;
/// Weights on angle error, angular velocity and torque in `L = φ² + qω ω² + r u²`.
const Q_OMEGA: f64 = 0.1;
const R_U: f64 = 0.1;

/// Angle from upright, wrapped to `[−π, π)`.
fn angle_error(theta: f64) -> f64 {
    (theta - PI + PI).rem_euclid(TAU) - PI
}

fn cost(x: &[f64], u: f64) -> f64 {
    let phi = angle_error(x[0]);
    phi * phi + Q_OMEGA * x[1] * x[1] + R_U * u * u
}

/// A closed-loop run: times, unwrapped angle θ in degrees (0 = down), torques,
/// the discounted cost actually incurred, and whether it ends balanced.
struct Run {
    t: Vec<f64>,
    theta_deg: Vec<f64>,
    u: Vec<f64>,
    cost: f64,
    balanced: bool,
}

fn simulate(plant: &Pendulum, x0: [f64; 2], mut policy: impl FnMut(&[f64]) -> f64) -> Run {
    let steps = (T_SIM / DT).round() as usize;
    let (mut t, mut theta_deg, mut u) = (Vec::new(), Vec::new(), Vec::new());
    let mut last_errors = Vec::new();
    let mut x = x0.to_vec();
    let mut j = 0.0;
    for k in 0..steps {
        let uk = policy(&x).clamp(-U_MAX, U_MAX);
        let next = rk4_step(plant, 0.0, &x, &[uk], DT);
        j += (-RHO * k as f64 * DT).exp() * 0.5 * DT * (cost(&x, uk) + cost(&next, uk));
        t.push(k as f64 * DT);
        theta_deg.push(x[0].to_degrees());
        last_errors.push(angle_error(x[0]).abs());
        u.push(uk);
        x = next;
    }
    // Balanced: within 5° of upright for the last 2 s.
    let balanced = last_errors[steps - 40..]
        .iter()
        .all(|e| e.to_degrees() < 5.0);
    Run {
        t,
        theta_deg,
        u,
        cost: j,
        balanced,
    }
}

fn main() -> anyhow::Result<()> {
    let plant = Pendulum {
        damping: 0.1,
        ..Pendulum::default()
    };

    // LQR on the linearization at the top, φ = θ − π: φ̈ = (g/l) φ − d φ̇ + u/(ml²).
    let ml2 = plant.mass * plant.length * plant.length;
    let a = Mat::from_fn(2, 2, |i, j| {
        [
            [-RHO / 2.0, 1.0],
            [plant.g / plant.length, -plant.damping - RHO / 2.0],
        ][i][j]
    });
    let b = Mat::from_fn(2, 1, |i, _| [0.0, 1.0 / ml2][i]);
    let q = Mat::from_fn(2, 2, |i, j| if i == j { [1.0, Q_OMEGA][i] } else { 0.0 });
    let r = Mat::from_fn(1, 1, |_, _| R_U);
    let k = lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref())?.k;
    println!(
        "LQR gain at the top: K = [{:.3}, {:.3}]",
        k[(0, 0)],
        k[(0, 1)]
    );
    let lqr_policy = |x: &[f64]| -(k[(0, 0)] * angle_error(x[0]) + k[(0, 1)] * x[1]);

    // HJB on the full state space: θ periodic, θ̇ bounded.
    let config = HjbConfig {
        grid: Grid2 {
            axes: [
                Axis::periodic(0.0, TAU, 151),
                Axis::bounded(-OMEGA_MAX, OMEGA_MAX, 151),
            ],
        },
        controls: (0..=20).map(|i| -U_MAX + 0.3 * f64::from(i)).collect(),
        dt: DT,
        discount_rate: RHO,
        tol: 1e-6,
        max_iter: 20_000,
    };
    let start = std::time::Instant::now();
    let hjb = solve_hjb(&plant, cost, &config);
    println!(
        "HJB value iteration: {} sweeps on {} nodes × {} controls, {:.1} s",
        hjb.history.len(),
        config.grid.len(),
        config.controls.len(),
        start.elapsed().as_secs_f64()
    );
    let hjb_policy = |x: &[f64]| hjb.control(&plant, cost, x);

    println!("\nDiscounted cost over {T_SIM} s (HJB's prediction V(x₀) in brackets):");
    let mut runs = Vec::new();
    for (label, x0) in [
        ("near the top", [PI + 0.15, 0.0]),
        ("hanging down", [0.01, 0.0]),
    ] {
        let lq = simulate(&plant, x0, lqr_policy);
        let hj = simulate(&plant, x0, hjb_policy);
        println!(
            "  {label:<13} LQR {:>7.2} (balanced at end: {:<5})  HJB {:>7.2} [{:.2}] (balanced at end: {})",
            lq.cost,
            lq.balanced,
            hj.cost,
            hjb.value(&x0),
            hj.balanced
        );
        runs.push((label, lq, hj));
    }

    // Maps over the grid: θ left→right (upright in the middle), θ̇ top (+) → bottom (−).
    let (nt, nw) = (config.grid.axes[0].n, config.grid.axes[1].n);
    let map = |f: &dyn Fn(usize) -> f64| Mat::from_fn(nw, nt, |i, j| f(j * nw + (nw - 1 - i)));
    let value_map = map(&|k| hjb.values[k]);
    let policy_map = map(&|k| hjb.node_control(k));

    let (_, lq, hj) = &runs[1];
    let path = skeg_lab_examples::output_path("ch11", "hjb_pendulum.png");
    Figure::new(2, 2)
        .panel_size(560, 400)
        .panel(
            ImagePlot::new(value_map)
                .title("V(θ, θ̇): θ 0→2π across (top at center), θ̇ +10→−10 down")
                .colormap(Colormap::Viridis)
                .stretch(),
        )
        .panel(
            ImagePlot::new(policy_map)
                .title("HJB policy u(θ, θ̇): red +3, blue −3 (mostly bang-bang)")
                .colormap(Colormap::RdBu)
                .range(-U_MAX, U_MAX)
                .stretch(),
        )
        .panel(
            LinePlot::new()
                .title("Swing-up from hanging down")
                .x_label("Time (s)")
                .y_label("θ (deg): 0 = down, ±180 = up")
                .series(Series::line(&lq.t, &lq.theta_deg).label("LQR, clipped to ±3"))
                .series(Series::line(&hj.t, &hj.theta_deg).label("HJB"))
                .series(
                    Series::line(&[0.0, T_SIM], &[180.0, 180.0])
                        .dashed()
                        .label("upright"),
                )
                .series(Series::line(&[0.0, T_SIM], &[-180.0, -180.0]).dashed()),
        )
        .panel(
            LinePlot::new()
                .title("Torque")
                .x_label("Time (s)")
                .y_label("u (N·m)")
                .y_range(-3.5, 3.5)
                .series(Series::line(&lq.t, &lq.u).label("LQR, clipped"))
                .series(Series::line(&hj.t, &hj.u).label("HJB")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
