//! Section 11.1, Fig. 11.1: how many Fourier modes a localized Gaussian needs.
//!
//! `u(x) = exp(−σ x²)` on `n = 80` points of `[−10, 10)` for `σ = 0.1, 1, 10`:
//! (a) the three pulses, (b) their normalized spectra `|û_k| / max|û|`, (c) the
//! `σ = 1` pulse rebuilt from `N = 3, 5, …, 39` modes, (d) the 2-norm error against
//! the number of modes. The narrower the pulse, the more modes it needs: the
//! motivation for bases tailored to the data (POD).
//!
//! The book prints no code for this figure. The notebook (`CH11_SEC01_1_Fig11p1`)
//! keeps the shifted indices `n/2 − 1 − jj … n/2 + jj`, i.e. wavenumbers
//! `−(jj+1) … jj`, one more negative than positive, so its reconstructions are
//! complex; and it labels the result after `j` passes "`2(j+1)+1` modes" when it holds
//! `2j` modes (the first point, labeled 3 modes, has none). Here the truncation is
//! symmetric, `|k| ≤ K`, which is exactly `2K + 1` modes and stays real.
//!
//! Run: `cargo run -p ch11-rom --bin fourier_gaussian`

use ch11_rom::{figure_path, fourier_truncate, periodic_grid};
use skeg_lab::plot::plotters::style::{BLACK, BLUE, RED, RGBColor};
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::spectral::{fft, fftshift};

fn main() -> anyhow::Result<()> {
    let (length, n) = (20.0, 80);
    let x = periodic_grid(length, n);
    let cases: [(f64, RGBColor, &str); 3] = [
        (10.0, BLUE, "sigma = 10"),
        (0.1, RED, "sigma = 0.1"),
        (1.0, BLACK, "sigma = 1"),
    ];
    let pulses: Vec<Vec<f64>> = cases
        .iter()
        .map(|(s, _, _)| x.iter().map(|v| (-s * v * v).exp()).collect())
        .collect();

    // (a) and (b).
    let mut pa = LinePlot::new()
        .title("(a) u(x) = exp(-sigma x^2)")
        .x_label("x")
        .y_label("u(x)");
    let mut pb = LinePlot::new()
        .title("(b) normalized spectrum |u^(k)|")
        .x_label("mode")
        .y_label("|u^(k)| / max");
    let modes: Vec<f64> = (0..n).map(|k| k as f64 - (n / 2) as f64).collect();
    for ((_, color, label), u) in cases.iter().zip(&pulses) {
        pa = pa.series(Series::line(&x, u).color(*color).label(*label));
        let mag: Vec<f64> = fftshift(&fft(u)).iter().map(|c| c.norm()).collect();
        let peak = mag.iter().copied().fold(0.0, f64::max);
        let norm: Vec<f64> = mag.iter().map(|m| m / peak).collect();
        pb = pb.series(Series::line(&modes, &norm).color(*color));
        pb = pb.series(Series::points(&modes, &norm).color(*color).width(2));
    }

    // (c): σ = 1 from N = 2K + 1 modes.
    let u1 = &pulses[2];
    let mut pc = LinePlot::new()
        .title("(c) sigma = 1 from N = 3, 5, ..., 39 modes")
        .x_label("x")
        .y_label("u(x)")
        .x_range(-10.0, 10.0);
    for kmax in 1..=19 {
        let shade = 200 - (10 * kmax) as u8;
        pc = pc.series(
            Series::line(&x, &fourier_truncate(u1, kmax))
                .color(RGBColor(shade, shade, shade))
                .width(1),
        );
    }
    pc = pc.series(Series::line(&x, u1).color(RED).dashed().label("exact"));

    // (d): error against N.
    let mut pd = LinePlot::new()
        .title("(d) L2 error of the N-mode representation")
        .x_label("# of modes N")
        .y_label("||u - u_N||_2")
        .log_y(true)
        .x_range(0.0, 40.0);
    let counts: Vec<f64> = (1..=19).map(|k| f64::from(2 * k + 1)).collect();
    for ((_, color, label), u) in cases.iter().zip(&pulses) {
        let err: Vec<f64> = (1..=19)
            .map(|kmax| {
                fourier_truncate(u, kmax)
                    .iter()
                    .zip(u)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        println!(
            "{label}: error with 3 modes {:.2e}, 11 modes {:.2e}, 39 modes {:.2e}",
            err[0], err[4], err[18]
        );
        pd = pd.series(Series::line(&counts, &err).color(*color).label(*label));
    }

    let path = figure_path("fig11_1_fourier_gaussian.png");
    Figure::new(2, 2)
        .panel_size(640, 440)
        .panel(pa)
        .panel(pb)
        .panel(pc)
        .panel(pd)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
