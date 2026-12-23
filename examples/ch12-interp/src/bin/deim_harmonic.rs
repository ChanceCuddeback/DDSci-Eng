//! Section 12.5, the DEIM algorithm illustrated (Table 12.1, Fig. 12.15).
//!
//! As in the figure, the nonlinear basis `Ξ_p` is taken to be the ten Gauss–Hermite
//! modes of Sec. 12.1, for illustration only. The first DEIM point is the maximum of
//! `|ξ₁|`; each later point is the maximum of the residual `R_j = ξ_j − Ξ_{j−1} c`,
//! where `c` makes `R_j` vanish at the points already chosen.
//!
//! * `fig12_15_deim_steps.png`: `ξ₁` and the first point (red); `ξ₂`, its residual
//!   `R₂` and the second point (green); `ξ₃`, `R₃` and the third point (blue).
//!
//! The book gives no code for this figure; the points come from
//! `skeg_lab_interp::deim` and the residuals are recomputed here for plotting.

use ch12_interp::{figure_path, hermite_modes};
use skeg_lab::core::linalg::solve;
use skeg_lab::interp::{deim, select_rows};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Series};

fn main() -> anyhow::Result<()> {
    let (x, psi) = hermite_modes();
    let idx = deim(psi.as_ref())?;
    println!(
        "DEIM points for the 10 modes (1-based): {:?}",
        idx.iter().map(|i| i + 1).collect::<Vec<_>>()
    );
    let colors = [
        RGBColor(220, 0, 0),
        RGBColor(0, 160, 0),
        RGBColor(0, 0, 230),
    ];
    let mut fig = Figure::new(3, 1).panel_size(800, 260);
    for j in 0..3 {
        let xi: Vec<f64> = psi.col(j).iter().copied().collect();
        // R_j = ξ_j − Ξ_{j−1} (PᵀΞ_{j−1})⁻¹ Pᵀ ξ_j (R₁ = ξ₁).
        let res: Vec<f64> = if j == 0 {
            xi.clone()
        } else {
            let prev = psi.subcols(0, j);
            let c = solve(
                select_rows(prev, &idx[..j]).as_ref(),
                select_rows(psi.subcols(j, 1), &idx[..j]).as_ref(),
            );
            let fit = prev * &c;
            xi.iter()
                .enumerate()
                .map(|(i, v)| v - fit[(i, 0)])
                .collect()
        };
        let p = idx[j];
        let mut plot = LinePlot::new()
            .title(format!(
                "step {}: ξ{} (gray), residual R{} (black), point x{}",
                j + 1,
                j + 1,
                j + 1,
                p + 1
            ))
            .x_range(-4.0, 4.0)
            .series(
                Series::line(&x, &xi)
                    .color(RGBColor(160, 160, 160))
                    .dashed(),
            )
            .series(Series::line(&x, &res).color(RGBColor(0, 0, 0)));
        for (k, &q) in idx[..=j].iter().enumerate() {
            plot = plot.series(Series::points(&[x[q]], &[res[q]]).color(colors[k]).width(7));
        }
        fig = fig.panel(plot);
    }
    fig.save(figure_path("fig12_15_deim_steps.png"))?;
    println!("wrote output/ch12/fig12_15_deim_steps.png");
    Ok(())
}
