//! Section 8.8, "Inverting the dynamics": open-loop control by plant inversion
//! `K = G⁻¹` fails when the model is slightly wrong and `G` is unstable.
//!
//! Values from `CH08_SEC08_3_PlantInversion`: the model is `G = (s+1)/(s−2)`,
//! the true plant `G_true = (s+0.9)/(s−1.9)`. With `K = 1/G`, the loop
//! `L = K G_true` should be one, but the unstable pole at 1.9 is no longer
//! cancelled: the open-loop step response diverges, and closing a unity
//! feedback loop around `L` does not rescue it either.
//!
//! Run: `cargo run -p ch08-control --bin plant_inversion`

use skeg_lab::control::{TransferFunction, margins, step};
use skeg_lab::core::grid::logspace;
use skeg_lab::plot::{Figure, LinePlot, Series};

use ch08_control::{figure_path, fmt_eigs};

fn main() -> anyhow::Result<()> {
    let s = TransferFunction::s();
    let g = (&s + 1.0) / (&s - 2.0);
    let g_true = (&s + 0.9) / (&s - 1.9);
    let k = 1.0 / &g;
    let l = &k * &g_true;
    println!("model G =\n{g}\n\ncontroller K = 1/G =\n{k}\n\nL = K G_true =\n{l}\n");
    println!("poles of L: {}", fmt_eigs(&l.poles()?));
    println!("zeros of L: {}", fmt_eigs(&l.zeros()?));
    println!(
        "L(0) = {:.4}, L(∞) = 1: |L| ≈ 1 everywhere, yet L is unstable",
        l.freq(0.0).re
    );

    let m = margins(&l, &logspace(-3.0, 3.0, 2000));
    println!(
        "margins of L: {} gain crossover(s), {} phase crossover(s), min|1+L| = {:.4} at ω = {:.3}",
        m.gain_crossovers.len(),
        m.phase_crossovers.len(),
        m.stability.value,
        m.stability.omega
    );
    let closed = l.feedback(&TransferFunction::gain(1.0));
    println!(
        "unity feedback around L: poles {} (stable: {})",
        fmt_eigs(&closed.poles()?),
        closed.is_stable()?
    );

    let (dt, n) = (0.005, 601);
    let t: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
    let y_true = step(&l.to_ss()?, 0, dt, n)?.output(0);
    let y_model = step(&(&k * &g).to_ss()?, 0, dt, n)?.output(0);
    let path = figure_path("plant_inversion");
    Figure::new(1, 1)
        .panel_size(800, 480)
        .panel(
            LinePlot::new()
                .title("Open-loop step response with K = 1/G")
                .x_label("Time (s)")
                .y_label("Output y")
                .series(Series::line(&t, &y_model).label("model: K G = 1"))
                .series(Series::line(&t, &y_true).label("true plant: K G_true")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
