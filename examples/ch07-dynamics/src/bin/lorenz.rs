//! Section 7.1 (Fig. 7.1): a chaotic trajectory of the Lorenz system
//! `ẋ = σ (y − x)`, `ẏ = x (ρ − z) − y`, `ż = x y − β z` with `σ = 10`, `ρ = 28`,
//! `β = 8/3`, from `(0, 1, 20)` over `t ∈ [0, 50]` sampled every `Δt = 0.001`
//! (`CH07_SEC01_SimulateLorenz`).
//!
//! Run: `cargo run --release -p ch07-dynamics --bin lorenz`

use ch07_dynamics::{figure_path, row, simulate};
use skeg_lab::dynamics::systems::Lorenz;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, Plot3d, Series3d};

fn main() -> anyhow::Result<()> {
    let x0 = [0.0, 1.0, 20.0];
    let x = simulate(&Lorenz::default(), &x0, 0.001, 50_001, 10);
    let (a, b, c) = (row(&x, 0), row(&x, 1), row(&x, 2));
    println!(
        "x(50) = ({:.4}, {:.4}, {:.4})",
        a[a.len() - 1],
        b[b.len() - 1],
        c[c.len() - 1]
    );
    let path = figure_path("lorenz.png");
    Figure::new(1, 1)
        .panel_size(800, 700)
        .panel(
            Plot3d::new()
                .title("Lorenz attractor")
                .view(-1.97, 0.31)
                .series(Series3d::line(&a, &b, &c))
                .series(
                    Series3d::points(&x0[..1], &x0[1..2], &x0[2..])
                        .color(RGBColor(220, 0, 0))
                        .label("x(0)"),
                ),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
