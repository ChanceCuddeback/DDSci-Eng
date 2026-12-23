//! Section 2.2: spectral derivative vs finite differences (Figs. 2.11–2.12).
//!
//! For a smooth periodic function the spectral derivative converges faster than any
//! power of the grid spacing; a forward difference converges only like `Δx`.
//!
//! Run: `cargo run -p ch02-fourier --bin spectral_derivative`

use ch02_fourier::{figure_path, gaussian_cosine};
use skeg_lab::core::grid::arange;
use skeg_lab::plot::plotters::style::BLACK;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::spectral::{forward_difference, spectral_derivative};

fn max_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn main() -> anyhow::Result<()> {
    let (x, f, df, l) = gaussian_cosine();
    let fd = forward_difference(&f, x[1] - x[0]);
    let sp = spectral_derivative(&f, l);
    println!(
        "n = {}: max error finite difference {:.2e}, spectral {:.2e}",
        x.len(),
        max_err(&fd, &df),
        max_err(&sp, &df)
    );

    // Convergence with grid size for the same function.
    let ns = [8usize, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024];
    let (mut e_fd, mut e_sp) = (Vec::new(), Vec::new());
    for &n in &ns {
        let xs = arange(-l / 2.0, l / 2.0, l / n as f64);
        let fs: Vec<f64> = xs.iter().map(|s| s.cos() * (-s * s / 25.0).exp()).collect();
        let exact: Vec<f64> = xs
            .iter()
            .zip(&fs)
            .map(|(s, v)| -(s.sin() * (-s * s / 25.0).exp() + 2.0 / 25.0 * s * v))
            .collect();
        e_fd.push(max_err(&forward_difference(&fs, xs[1] - xs[0]), &exact));
        // Floor at machine precision so the log axis stays finite.
        e_sp.push(max_err(&spectral_derivative(&fs, l), &exact).max(1e-16));
    }
    let nf: Vec<f64> = ns.iter().map(|&n| n as f64).collect();

    let path = figure_path("spectral_derivative.png");
    Figure::new(2, 1)
        .panel_size(900, 420)
        .panel(
            LinePlot::new()
                .title("Derivative of cos(x) exp(-x²/25), n = 128")
                .x_label("x")
                .series(
                    Series::line(&x, &df)
                        .label("true derivative")
                        .color(BLACK)
                        .width(3),
                )
                .series(Series::line(&x, &fd).label("finite difference").dashed())
                .series(Series::line(&x, &sp).label("FFT derivative").dashed()),
        )
        .panel(
            LinePlot::new()
                .title("Max error vs number of grid points")
                .x_label("n")
                .log_y(true)
                .series(Series::line(&nf, &e_fd).label("finite difference (O(Δx))"))
                .series(Series::line(&nf, &e_sp).label("spectral (to machine precision)")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
