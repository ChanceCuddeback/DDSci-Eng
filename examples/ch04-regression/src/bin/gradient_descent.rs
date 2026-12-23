//! Figs. 4.4–4.6 (Section 4.2): steepest descent with an exact line search on the
//! convex `f = x² + 3y²` and on a nonconvex surface with two minima, and alternating
//! (coordinate) descent on the same surface.
//!
//! On the quadratic each step is orthogonal to the last, so the path zig-zags into the
//! origin. On the nonconvex surface, where the descent ends depends on where it starts.
//!
//! The notebook builds `RectBivariateSpline(x, y, F)` with `F` indexed `[y, x]` (from
//! `meshgrid`), so `F_interp(a, b)` is `F(b, a)`, the transposed surface, while its
//! gradient interpolants give `(F_x(b, a), F_y(b, a))`: the transposed surface's
//! gradient with its components swapped. Its descent direction is therefore not the
//! gradient of the function it line-searches. Here the surface and its gradient are
//! evaluated analytically.

use ch04_regression::figure_path;
use skeg_lab::core::grid::arange;
use skeg_lab::plot::plotters::style::BLACK;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab::regression::{coordinate_search, gradient_descent};

/// The nonconvex surface of Fig. 4.5: a broad well at (−3, −3), a narrower one at (3, 3).
fn surface(p: &[f64]) -> f64 {
    let (x, y) = (p[0], p[1]);
    let e1 = (-0.05 * (3.0 * (x + 3.0).powi(2) + (y + 3.0).powi(2))).exp();
    let e2 = (-0.1 * (3.0 * (x - 3.0).powi(2) + (y - 3.0).powi(2))).exp();
    1.5 - 1.6 * e1 + 0.5 - e2
}

fn surface_grad(p: &[f64]) -> Vec<f64> {
    let (x, y) = (p[0], p[1]);
    let e1 = (-0.05 * (3.0 * (x + 3.0).powi(2) + (y + 3.0).powi(2))).exp();
    let e2 = (-0.1 * (3.0 * (x - 3.0).powi(2) + (y - 3.0).powi(2))).exp();
    vec![
        0.48 * (x + 3.0) * e1 + 0.6 * (x - 3.0) * e2,
        0.16 * (y + 3.0) * e1 + 0.2 * (y - 3.0) * e2,
    ]
}

fn xy(points: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    points.iter().map(|p| (p[0], p[1])).unzip()
}

fn main() -> anyhow::Result<()> {
    // Convex quadratic from (3, 2), stopping when f changes by less than 1e-6.
    let quad = gradient_descent(
        |p| p[0] * p[0] + 3.0 * p[1] * p[1],
        |p| vec![2.0 * p[0], 6.0 * p[1]],
        &[3.0, 2.0],
        100,
        1e-6,
    );
    println!("f = x² + 3y² from (3, 2):");
    for (k, (p, f)) in quad.points.iter().zip(&quad.values).enumerate() {
        println!("  {k}: ({:+.6}, {:+.6})  f = {f:.3e}", p[0], p[1]);
    }
    let mut quad_plot = LinePlot::new()
        .title("Steepest descent on x² + 3y²")
        .x_label("x")
        .y_label("y")
        .x_range(-4.0, 4.0)
        .y_range(-2.5, 2.5);
    // Level sets through the iterates: x² + 3y² = f_k.
    let t = arange(0.0, std::f64::consts::TAU + 0.01, 0.01);
    for &c in quad.values.iter().take(5) {
        let ex: Vec<f64> = t.iter().map(|s| c.sqrt() * s.cos()).collect();
        let ey: Vec<f64> = t.iter().map(|s| (c / 3.0).sqrt() * s.sin()).collect();
        quad_plot = quad_plot.series(Series::line(&ex, &ey).color(BLACK).width(1));
    }
    let (px, py) = xy(&quad.points);
    quad_plot = quad_plot
        .series(Series::line(&px, &py).label("path").color(PALETTE[0]))
        .series(Series::points(&px, &py).color(PALETTE[0]).width(4));

    // Nonconvex surface from three starts: gradient descent and alternating descent.
    let starts = [[4.0, 0.0], [0.0, -5.0], [-5.0, 2.0]];
    let grid = arange(-6.0, 6.1, 0.1);
    let mut gd_plot = LinePlot::new()
        .title("Steepest descent, nonconvex surface")
        .x_label("x")
        .y_label("y")
        .x_range(-6.0, 6.0)
        .y_range(-6.0, 6.0);
    let mut alt_plot = LinePlot::new()
        .title("Alternating descent (grid 0.1)")
        .x_label("x")
        .y_label("y")
        .x_range(-6.0, 6.0)
        .y_range(-6.0, 6.0);
    let minima = Series::points(&[-3.0, 3.0], &[-3.0, 3.0])
        .color(BLACK)
        .width(6);
    for (s, color) in starts.into_iter().zip(PALETTE) {
        let gd = gradient_descent(surface, surface_grad, &s, 9, 1e-6);
        let alt = coordinate_search(surface, &s, &[&grid, &grid], 2);
        let end = gd.points.last().expect("path includes the start");
        let alt_end = alt.points.last().expect("path includes the start");
        println!(
            "from ({:+}, {:+}): descent → ({:+.3}, {:+.3}) f = {:.4} in {} steps; \
             alternating → ({:+.1}, {:+.1}) f = {:.4}",
            s[0],
            s[1],
            end[0],
            end[1],
            gd.values.last().expect("nonempty"),
            gd.points.len() - 1,
            alt_end[0],
            alt_end[1],
            alt.values.last().expect("nonempty"),
        );
        let label = format!("start ({}, {})", s[0], s[1]);
        let (gx, gy) = xy(&gd.points);
        gd_plot = gd_plot
            .series(Series::line(&gx, &gy).label(label.clone()).color(color))
            .series(Series::points(&gx, &gy).color(color).width(3));
        let (ax, ay) = xy(&alt.points);
        alt_plot = alt_plot
            .series(Series::line(&ax, &ay).label(label).color(color))
            .series(Series::points(&ax, &ay).color(color).width(3));
    }
    gd_plot = gd_plot.series(minima.clone());
    alt_plot = alt_plot.series(minima);

    let path = figure_path("gradient_descent.png");
    Figure::new(1, 3)
        .panel_size(520, 480)
        .panel(quad_plot)
        .panel(gd_plot)
        .panel(alt_plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
