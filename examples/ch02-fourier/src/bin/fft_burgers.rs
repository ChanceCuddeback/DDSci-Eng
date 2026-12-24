//! Section 2.3: Burgers' equation, solved pseudo-spectrally (Fig. 2.15).
//!
//! Derivatives come from the FFT and the nonlinear term `u u_x` is formed pointwise.
//! Taller parts of the wave travel faster, so the front steepens into a shock that
//! the small viscosity `ν = 0.001` barely resists.
//!
//! Run: `cargo run -p ch02-fourier --bin fft_burgers`

use ch02_fourier::{burgers_solution, save_pde_figure};
use skeg_lab_examples::timed;

fn main() -> anyhow::Result<()> {
    // RK4 at Δt = 0.025 / 20: the advective CFL limit here is about Δt < 0.018.
    let sol = timed("RK4, 1980 steps of 1000 points", || burgers_solution(20));
    let max_slope = |j: usize| {
        (1..sol.x.len())
            .map(|i| (sol.u[(i, j)] - sol.u[(i - 1, j)]).abs() / (sol.x[i] - sol.x[i - 1]))
            .fold(0.0, f64::max)
    };
    for j in [0, 40, 99] {
        println!("t = {:.3}: max |u_x| = {:.2}", sol.t[j], max_slope(j));
    }
    save_pde_figure(
        &sol,
        "Burgers' equation u_t + u u_x = 0.001 u_xx",
        0.3,
        "fft_burgers.png",
    )
}
