//! Shared helpers for the Chapter 7 examples.

use skeg_lab::Mat;
use skeg_lab::dynamics::{Dynamics, rk4};

/// `output/ch07/<name>`.
pub fn figure_path(name: &str) -> std::path::PathBuf {
    skeg_lab_examples::output_path("ch07", name)
}

/// `samples` states of `sys` spaced `dt` apart, starting at `x0`, integrated by RK4
/// with `substeps` steps per sample, as a snapshot matrix (`n × samples`).
///
/// The notebooks use `odeint` with tolerances of `1e-12`; RK4 at `dt / substeps =
/// 1e-4` is accurate to about `1e-12` per step on the Lorenz system, so trajectories
/// agree with the notebooks' until chaos amplifies the round-off (after a few tens of
/// time units).
pub fn simulate<D: Dynamics>(sys: &D, x0: &[f64], dt: f64, samples: usize, substeps: usize) -> Mat {
    let traj = rk4(sys, x0, dt / substeps as f64, (samples - 1) * substeps);
    let n = x0.len();
    Mat::from_fn(n, samples, |i, k| traj.x[k * substeps][i])
}

/// Row `i` of a snapshot matrix as a vector.
pub fn row(x: &Mat, i: usize) -> Vec<f64> {
    (0..x.ncols()).map(|k| x[(i, k)]).collect()
}

/// `n` sample times `0, dt, …, (n − 1) dt`.
pub fn times(n: usize, dt: f64) -> Vec<f64> {
    (0..n).map(|k| k as f64 * dt).collect()
}
