//! Section 7.5 (Code 7.3, Fig. 7.12): HAVOK, a linear model on delay coordinates of
//! the Lorenz `x(t)`, forced by its last coordinate (`CH07_SEC05_HAVOK_Lorenz`).
//!
//! Code 7.3 uses `Δt = 0.01`, 10 delays and rank 10, and notes that the results are
//! more accurate with `Δt = 0.001`, 100 delays and rank 15; both are fitted here, and
//! the figure uses the second set:
//!
//! * the Lorenz `x(t)` and the delay-embedded attractor `(v₁, v₂, v₃)`;
//! * the forcing `v_r(t)`: quiet most of the time, with bursts just before `x` switches
//!   lobes, and a heavy-tailed (non-Gaussian) distribution;
//! * the regression matrix `A`, nearly skew-symmetric and tridiagonal;
//! * `v₁` from the forced linear model, driven by the measured `v_r`, against the data.
//!
//! The second setting needs singular values down to `3·10⁻¹³ σ₁`, below what faer's
//! QR-based SVD resolves for a matrix this long, so `havok` uses
//! `Svd::new_via_qr` (unblocked Householder QR, then the SVD of the small factor). With
//! faer's default SVD the fitted `A` is unstable on long records; with this one it
//! matches NumPy's.
//!
//! The Lorenz data come from RK4 with 10 substeps per sample, which agrees with the
//! notebook's `odeint` trajectory until chaos amplifies the difference; the regression
//! itself is checked against the notebook's on its own trajectory in
//! `tests/compare_python.rs`.
//!
//! Run: `cargo run --release -p ch07-dynamics --bin havok_lorenz`

use ch07_dynamics::{figure_path, row, simulate, times};
use skeg_lab::core::stats::histogram;
use skeg_lab::dynamics::systems::Lorenz;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Colormap, Figure, ImagePlot, LinePlot, Plot3d, Series, Series3d};
use skeg_lab::sysid::havok;

fn main() -> anyhow::Result<()> {
    let x0 = [-8.0, 8.0, 27.0];

    // Code 7.3 as printed.
    let dt = 0.01;
    let x = simulate(&Lorenz::default(), &x0, dt, 5001, 100);
    let book = havok(&row(&x, 0), 10, 10, dt)?;
    let sim = book.simulate(dt)?;
    let fit_err = |m: &skeg_lab::sysid::Havok, s: &skeg_lab::Mat| {
        let v1 = m.v.col(0);
        let num: f64 = (0..s.nrows()).map(|k| (s[(k, 0)] - v1[k]).powi(2)).sum();
        (num / v1.squared_norm_l2()).sqrt()
    };
    println!(
        "Code 7.3 (dt = 0.01, 10 delays, r = 10): A[0, 1] = {:.4}, B[8] = {:.4}, v1 relative error {:.3e}",
        book.a[(0, 1)],
        book.b[(8, 0)],
        fit_err(&book, &sim)
    );

    // The more accurate setting.
    let dt = 0.001;
    let n = 50_001;
    let x = simulate(&Lorenz::default(), &x0, dt, n, 10);
    let xs = row(&x, 0);
    let (stackmax, r) = (100, 15);
    let model = havok(&xs, stackmax, r, dt)?;
    let sim = model.simulate(dt)?;
    println!(
        "dt = 0.001, 100 delays, r = 15: v1 relative error {:.3e}",
        fit_err(&model, &sim)
    );
    let vr = model.forcing();
    let t_v = times(vr.len(), dt);
    let t_x = times(n, dt);

    // Distribution of the forcing against a Gaussian of the same variance.
    let sd = (vr.iter().map(|v| v * v).sum::<f64>() / vr.len() as f64).sqrt();
    let edges: Vec<f64> = (0..=80)
        .map(|k| -8.0 * sd + 16.0 * sd * f64::from(k) / 80.0)
        .collect();
    let counts = histogram(vr.iter().copied(), &edges);
    let width = edges[1] - edges[0];
    let centers: Vec<f64> = edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    let density: Vec<f64> = counts
        .iter()
        .map(|c| c / (vr.len() as f64 * width))
        .collect();
    let gauss: Vec<f64> = centers
        .iter()
        .map(|z| (-0.5 * (z / sd).powi(2)).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt()))
        .collect();
    let (cd, dd): (Vec<f64>, Vec<f64>) = centers
        .iter()
        .zip(&density)
        .filter(|&(_, &d)| d > 0.0)
        .map(|(&c, &d)| (c, d))
        .unzip();
    let tail = vr.iter().filter(|v| v.abs() > 4.0 * sd).count() as f64 / vr.len() as f64;
    println!("fraction of |v_r| > 4σ: {tail:.2e} (Gaussian: 6.3e-5)");

    let gray = RGBColor(90, 90, 90);
    let path = figure_path("havok_lorenz.png");
    Figure::new(2, 3)
        .panel_size(600, 460)
        .panel(
            LinePlot::new()
                .title("Lorenz x(t)")
                .x_label("t")
                .series(Series::line(&every(&t_x, 10), &every(&xs, 10)).color(gray)),
        )
        .panel(
            Plot3d::new()
                .title("Delay-embedded attractor")
                .axis_labels("v1", "v2", "v3")
                .series(Series3d::line(
                    &row_of(&model.v, 0),
                    &row_of(&model.v, 1),
                    &row_of(&model.v, 2),
                )),
        )
        .panel(
            ImagePlot::new(model.a.clone())
                .title(format!("A ({0} x {0})", r - 1))
                .colormap(Colormap::RdBu)
                .symmetric(),
        )
        .panel(
            LinePlot::new()
                .title(format!("Forcing v{r}(t)"))
                .x_label("t")
                .series(Series::line(&t_v, &vr).color(RGBColor(213, 94, 0))),
        )
        .panel(
            LinePlot::new()
                .title("Forcing distribution")
                .x_label(format!("v{r}"))
                .log_y(true)
                .y_range(1e-3, 1e3)
                .series(Series::points(&cd, &dd).width(3).label("data"))
                .series(Series::line(&centers, &gauss).dashed().label("Gaussian")),
        )
        .panel(
            LinePlot::new()
                .title("v1: data vs forced linear model")
                .x_label("t")
                .series(
                    Series::line(&t_v, &row_of(&model.v, 0))
                        .color(gray)
                        .width(2)
                        .label("data"),
                )
                .series(Series::line(&t_v, &row_of(&sim, 0)).dashed().label("HAVOK")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}

/// Column `j` of a samples-by-coordinates matrix as a vector.
fn row_of(m: &skeg_lab::Mat, j: usize) -> Vec<f64> {
    m.col(j).iter().copied().collect()
}

/// Every `k`-th entry, to keep line plots of long series light.
fn every(v: &[f64], k: usize) -> Vec<f64> {
    v.iter().step_by(k).copied().collect()
}
