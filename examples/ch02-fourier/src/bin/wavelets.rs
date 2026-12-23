//! Section 2.5: the Haar wavelets and the Mexican hat wavelet (Figs. 2.21–2.22).
//!
//! Run: `cargo run -p ch02-fourier --bin wavelets`

use ch02_fourier::figure_path;
use skeg_lab::core::grid::arange;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::spectral::{haar_wavelet, mexican_hat};

fn main() -> anyhow::Result<()> {
    let t = arange(-0.2, 1.2, 0.0005);
    let family = [
        (0, 0.0, "ψ_{1,0}: mother wavelet"),
        (1, 0.0, "ψ_{1/2,0}"),
        (1, 1.0, "ψ_{1/2,1/2}"),
    ];

    // Orthonormality on [0, 1), checked numerically.
    let grid: Vec<f64> = (0..4096).map(|i| (f64::from(i) + 0.5) / 4096.0).collect();
    let ip = |a: (i32, f64), b: (i32, f64)| {
        grid.iter()
            .map(|&s| haar_wavelet(s, a.0, a.1) * haar_wavelet(s, b.0, b.1))
            .sum::<f64>()
            / 4096.0
    };
    println!(
        "<ψ10,ψ10> = {:.3}, <ψ10,ψ21> = {:.3}, <ψ21,ψ22> = {:.3}",
        ip((0, 0.0), (0, 0.0)),
        ip((0, 0.0), (1, 0.0)),
        ip((1, 0.0), (1, 1.0))
    );

    let mut fig = Figure::new(2, 2).panel_size(600, 360);
    for (j, k, title) in family {
        let y: Vec<f64> = t.iter().map(|&s| haar_wavelet(s, j, k)).collect();
        fig = fig.panel(
            LinePlot::new()
                .title(format!("Haar {title}"))
                .x_label("t")
                .y_range(-1.75, 1.75)
                .series(Series::line(&t, &y)),
        );
    }
    let tm = arange(-5.0, 5.0, 0.001);
    let ym: Vec<f64> = tm.iter().map(|&s| mexican_hat(s)).collect();
    let path = figure_path("wavelets.png");
    fig.panel(
        LinePlot::new()
            .title("Mexican hat (1 - t²) exp(-t²/2)")
            .x_label("t")
            .series(Series::line(&tm, &ym)),
    )
    .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
