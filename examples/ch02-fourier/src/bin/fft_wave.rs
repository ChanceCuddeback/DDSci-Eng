//! Section 2.3: the one-way wave equation solved in Fourier space (Fig. 2.14).
//!
//! Each mode only rotates in phase, `û_k(t) = e^{−icκt} û_k(0)`, which translates
//! the profile at speed `c` without changing its shape.
//!
//! Run: `cargo run -p ch02-fourier --bin fft_wave`

use ch02_fourier::{save_pde_figure, wave_solution};

fn main() -> anyhow::Result<()> {
    let sol = wave_solution();
    let argmax = |j: usize| {
        (0..sol.x.len())
            .max_by(|&a, &b| sol.u[(a, j)].total_cmp(&sol.u[(b, j)]))
            .map_or(0.0, |i| sol.x[i])
    };
    let last = sol.t.len() - 1;
    println!(
        "peak moves from x = {:.2} to x = {:.2} in t = {:.3} (speed {:.3}; c = 2)",
        argmax(0),
        argmax(last),
        sol.t[last],
        (argmax(last) - argmax(0)) / sol.t[last]
    );
    save_pde_figure(
        &sol,
        "One-way wave equation u_t + 2 u_x = 0",
        0.3,
        "fft_wave.png",
    )
}
