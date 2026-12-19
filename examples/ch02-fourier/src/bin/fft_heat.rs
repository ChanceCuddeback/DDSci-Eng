//! Section 2.3: the heat equation solved in Fourier space (Fig. 2.13).
//!
//! Each Fourier mode decays independently, `û_k(t) = e^{−α²κ²t} û_k(0)`, so high
//! wavenumbers die first and the top hat smooths into a spreading Gaussian.
//!
//! Run: `cargo run -p ch02-fourier --bin fft_heat`

use ch02_fourier::{heat_solution, save_pde_figure};

fn main() -> anyhow::Result<()> {
    let sol = heat_solution();
    let col = |j: usize| (0..sol.x.len()).map(|i| sol.u[(i, j)]).collect::<Vec<_>>();
    let (u0, u_end) = (col(0), col(sol.t.len() - 1));
    let mass = |u: &[f64]| u.iter().sum::<f64>() * (sol.x[1] - sol.x[0]);
    println!(
        "peak: {:.3} -> {:.3}; total heat {:.6} -> {:.6} (conserved)",
        u0.iter().copied().fold(0.0, f64::max),
        u_end.iter().copied().fold(0.0, f64::max),
        mass(&u0),
        mass(&u_end)
    );
    save_pde_figure(&sol, "Heat equation u_t = u_xx", 0.25, "fft_heat.png")
}
