//! Section 8.7, Fig. 8.13: LQR stabilization of the inverted pendulum on a cart,
//! simulated on the full nonlinear dynamics with a step in the cart reference
//! from x = −1 to x = 1.
//!
//! Run: `cargo run -p ch08-control --bin lqr_cart_pendulum [-- --exact]`

use skeg_lab::Mat;
use skeg_lab::control::{ctrb, lqr};
use skeg_lab::core::linalg::{diag, eigenvalues, rank};
use skeg_lab::dynamics::rk4_controlled;
use skeg_lab::plot::{Figure, LinePlot, Series};
use std::f64::consts::PI;

use ch08_control::{
    STATE_LABELS, cart, every, feedback, figure_path, fmt_eigs, linear_model, upright,
};

fn main() -> anyhow::Result<()> {
    let (a, b) = linear_model(true);
    if ch08_control::exact_requested() {
        println!("Using the exact Jacobian (--exact) instead of the book's Eq. 8.68");
    }
    println!(
        "Open-loop eigenvalues of A: {}",
        fmt_eigs(&eigenvalues(a.as_ref())?)
    );
    let c = ctrb(a.as_ref(), b.as_ref());
    println!("rank(ctrb(A, B)) = {}", rank(c.as_ref(), None)?);

    // LQR design: Q = I, R = 0.0001.
    let q = Mat::identity(4, 4);
    let r = diag(&[1e-4]);
    let sol = lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref())?;
    println!(
        "K = {:.4?}",
        (0..4).map(|j| sol.k[(0, j)]).collect::<Vec<_>>()
    );
    println!(
        "Closed-loop poles: {}",
        fmt_eigs(&eigenvalues((&a - &b * &sol.k).as_ref())?)
    );

    // Nonlinear closed-loop simulation, x0 = [-1, 0, π + 0.1, 0], wr = [1, 0, π, 0].
    let x0 = [-1.0, 0.0, PI + 0.1, 0.0];
    let wr = upright(1.0);
    let dt = 0.001;
    let traj = rk4_controlled(&cart(), &x0, dt, 10_000, |_, x| {
        vec![feedback(&sol.k, x, &wr)]
    });
    let last = traj.x.last().unwrap();
    println!("final state: {last:.4?}");

    let t = every(&traj.t, 10);
    let mut plot = LinePlot::new()
        .title("LQR, nonlinear cart-pendulum")
        .x_label("Time")
        .y_label("State");
    for (i, name) in STATE_LABELS.iter().enumerate() {
        plot = plot.series(Series::line(&t, &every(&traj.component(i), 10)).label(*name));
    }
    let path = figure_path("lqr_cart_pendulum");
    Figure::new(1, 1)
        .panel_size(800, 560)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());

    Ok(())
}
