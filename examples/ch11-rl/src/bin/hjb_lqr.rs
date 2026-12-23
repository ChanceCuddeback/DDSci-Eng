//! The HJB equation recovers LQR for linear systems (2nd ed., Ch. 11).
//!
//! Solves the discounted HJB equation for the double integrator `ẍ = u` with cost
//! `x² + ẋ² + u²` on a grid (value iteration on the Bellman equation, see
//! `skeg_lab_rl::hjb`) and compares it with the closed form: `V(x) = xᵀSx` and
//! `u = −Kx` from the Riccati equation for `A − (ρ/2)I`.
//!
//! Run: `cargo run --release -p ch11-rl --bin hjb_lqr`

use skeg_lab::Mat;
use skeg_lab::control::lqr;
use skeg_lab::dynamics::Dynamics;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab_rl::{Axis, Grid2, HjbConfig, HjbSolution, solve_hjb};

const RHO: f64 = 0.5;
const U_MAX: f64 = 8.0;
const SPAN: f64 = 3.0;

/// `ẍ = u`.
struct DoubleIntegrator;

impl Dynamics for DoubleIntegrator {
    fn state_dim(&self) -> usize {
        2
    }
    fn input_dim(&self) -> usize {
        1
    }
    fn rhs(&self, _t: f64, x: &[f64], u: &[f64], dx: &mut [f64]) {
        dx[0] = x[1];
        dx[1] = u[0];
    }
}

fn cost(x: &[f64], u: f64) -> f64 {
    x[0] * x[0] + x[1] * x[1] + u * u
}

fn solve(points: usize, controls: usize, dt: f64) -> HjbSolution {
    let config = HjbConfig {
        grid: Grid2 {
            axes: [
                Axis::bounded(-SPAN, SPAN, points),
                Axis::bounded(-SPAN, SPAN, points),
            ],
        },
        controls: (0..controls)
            .map(|i| -U_MAX + 2.0 * U_MAX * i as f64 / (controls - 1) as f64)
            .collect(),
        dt,
        discount_rate: RHO,
        tol: 1e-9,
        max_iter: 20_000,
    };
    solve_hjb(&DoubleIntegrator, cost, &config)
}

fn main() -> anyhow::Result<()> {
    // Discounted LQR: the Riccati equation for A − (ρ/2) I gives S and K.
    let a = Mat::from_fn(2, 2, |i, j| [[-RHO / 2.0, 1.0], [0.0, -RHO / 2.0]][i][j]);
    let b = Mat::from_fn(2, 1, |i, _| [0.0, 1.0][i]);
    let sol = lqr(
        a.as_ref(),
        b.as_ref(),
        Mat::identity(2, 2).as_ref(),
        Mat::identity(1, 1).as_ref(),
    )?;
    let (s, k) = (sol.s, sol.k);
    println!(
        "Riccati: S = [[{:.4}, {:.4}], [{:.4}, {:.4}]], K = [{:.4}, {:.4}]",
        s[(0, 0)],
        s[(0, 1)],
        s[(1, 0)],
        s[(1, 1)],
        k[(0, 0)],
        k[(0, 1)]
    );
    let v_lqr = |x: &[f64]| {
        s[(0, 0)] * x[0] * x[0] + 2.0 * s[(0, 1)] * x[0] * x[1] + s[(1, 1)] * x[1] * x[1]
    };
    let u_lqr = |x: &[f64]| -(k[(0, 0)] * x[0] + k[(0, 1)] * x[1]);

    let probes = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.5], [0.7, -0.7], [1.2, 1.2]];
    println!("\nRefining the grid spacing h and the step Δt together:");
    println!("  points     h     Δt  sweeps  worst relative error of V at 5 probes");
    let mut finest = None;
    for (points, dt) in [(61, 0.2), (121, 0.1), (241, 0.05)] {
        let hjb = solve(points, 81, dt);
        let worst = probes
            .iter()
            .map(|x| (hjb.value(x) - v_lqr(x)).abs() / v_lqr(x))
            .fold(0.0, f64::max);
        println!(
            "  {points:>6} {:>6.3} {dt:>6.2} {:>7}  {worst:.3}",
            2.0 * SPAN / (points - 1) as f64,
            hjb.history.len()
        );
        finest = Some(hjb);
    }
    let hjb = finest.expect("at least one resolution");
    println!(
        "Errors are positive: bilinear interpolation overestimates a convex V, and\n\
         holding u over each step is slightly suboptimal. Both vanish as h, Δt → 0."
    );

    // Slices through the finest solution at ẋ = 0 and x = 0.
    let xs: Vec<f64> = (0..=120)
        .map(|i| -2.0 + 4.0 * f64::from(i) / 120.0)
        .collect();
    let slice = |f: &dyn Fn(&[f64]) -> f64, along_x: bool| -> Vec<f64> {
        xs.iter()
            .map(|&z| f(&if along_x { [z, 0.0] } else { [0.0, z] }))
            .collect()
    };
    let v_hjb = |x: &[f64]| hjb.value(x);
    let u_hjb = |x: &[f64]| hjb.control(&DoubleIntegrator, cost, x);
    let panel = |title: &str,
                 y_label: &str,
                 along_x: bool,
                 grid_f: &dyn Fn(&[f64]) -> f64,
                 exact: &dyn Fn(&[f64]) -> f64| {
        LinePlot::new()
            .title(title)
            .x_label(if along_x {
                "x (with ẋ = 0)"
            } else {
                "ẋ (with x = 0)"
            })
            .y_label(y_label)
            .series(
                Series::line(&xs, &slice(exact, along_x))
                    .width(3)
                    .label("LQR (Riccati)"),
            )
            .series(
                Series::line(&xs, &slice(grid_f, along_x))
                    .dashed()
                    .label("HJB on grid"),
            )
    };
    let path = skeg_lab_examples::output_path("ch11", "hjb_vs_lqr.png");
    Figure::new(2, 2)
        .panel_size(520, 380)
        .panel(panel("Value V(x, 0)", "cost-to-go", true, &v_hjb, &v_lqr))
        .panel(panel("Value V(0, ẋ)", "cost-to-go", false, &v_hjb, &v_lqr))
        .panel(panel("Policy u(x, 0)", "u", true, &u_hjb, &u_lqr))
        .panel(panel("Policy u(0, ẋ)", "u", false, &u_hjb, &u_lqr))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
