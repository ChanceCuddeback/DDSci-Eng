//! Section 3.3: compressed sensing of a two-tone signal (Fig. 3.6).
//!
//! The signal `cos(2π·97 t) + cos(2π·777 t)` is sampled at 128 random instants out
//! of 4096, far below the Nyquist rate. It is nearly sparse in the discrete cosine
//! basis, so both `CoSaMP` (greedy, 10 nonzeros) and basis pursuit (L1) recover its
//! spectrum from those few samples.
//!
//! Run: `cargo run -p ch03-sparsity --bin audio_cs`

use ch03_sparsity::{figure_path, rng, two_tone};
use rand::RngExt;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab::sparse::{BpOptions, basis_pursuit, cosamp};
use skeg_lab::spectral::{dct_matrix_rows, idct, psd};

fn main() -> anyhow::Result<()> {
    let n = 4096;
    let p = 128;
    let (t, x) = two_tone(n);
    let mut r = rng(32);
    // The notebook's sampling: p uniform random indices (repeats allowed).
    let perm: Vec<usize> = (0..p).map(|_| r.random_range(0..n)).collect();
    let y: Vec<f64> = perm.iter().map(|&i| x[i]).collect();
    let theta = dct_matrix_rows(n, &perm);

    let greedy = cosamp(theta.as_ref(), &y, 10, 1e-10, 10)?;
    let support: Vec<usize> = (0..n).filter(|&k| greedy.x[k] != 0.0).collect();
    println!(
        "CoSaMP: {} iterations, residual {:.2e}, support {support:?}",
        greedy.iterations, greedy.residual
    );
    let l1 = basis_pursuit(theta.as_ref(), &y, 0.0, &BpOptions::default())?;
    println!(
        "Basis pursuit: {} interior-point iterations, certified {}",
        l1.iterations, l1.certified
    );

    let error = |xr: &[f64]| {
        let num: f64 = x.iter().zip(xr).map(|(a, b)| (a - b).powi(2)).sum();
        (num / x.iter().map(|a| a * a).sum::<f64>()).sqrt()
    };
    let x_cosamp = idct(&greedy.x);
    let x_bp = idct(&l1.x);
    println!(
        "relative error: CoSaMP {:.3}, basis pursuit {:.3}",
        error(&x_cosamp),
        error(&x_bp)
    );

    let window =
        |v: &[f64]| -> (Vec<f64>, Vec<f64>) { (1024..=1280).map(|i| (t[i], v[i])).unzip() };
    let half = n / 2;
    let freq: Vec<f64> = (0..half).map(|k| k as f64).collect();
    let spectrum = |v: &[f64]| psd(v)[..half].to_vec();
    let (tw, xw) = window(&x);
    let (ts, ys): (Vec<f64>, Vec<f64>) = perm
        .iter()
        .filter(|&&i| (1024..=1280).contains(&i))
        .map(|&i| (t[i], x[i]))
        .unzip();
    let time_panel = |title: &str, v: &[f64], color| {
        let (tw, vw) = window(v);
        LinePlot::new()
            .title(title)
            .y_range(-2.0, 2.0)
            .series(Series::line(&tw, &vw).color(color))
    };
    let freq_panel = |title: &str, v: &[f64], color| {
        LinePlot::new()
            .title(title)
            .x_range(0.0, 1024.0)
            .y_range(0.0, 1200.0)
            .series(Series::line(&freq, &spectrum(v)).color(color))
    };
    let black = skeg_lab::plot::plotters::style::BLACK;
    let fig = Figure::new(3, 2)
        .panel_size(600, 320)
        .panel(
            LinePlot::new()
                .title("Signal and random samples")
                .y_range(-2.0, 2.0)
                .series(Series::line(&tw, &xw).color(black))
                .series(Series::points(&ts, &ys).color(PALETTE[1]).width(5)),
        )
        .panel(freq_panel("PSD", &x, black))
        .panel(time_panel("CoSaMP reconstruction", &x_cosamp, PALETTE[1]))
        .panel(freq_panel("CoSaMP PSD", &x_cosamp, PALETTE[1]))
        .panel(time_panel(
            "Basis pursuit reconstruction",
            &x_bp,
            PALETTE[0],
        ))
        .panel(freq_panel("Basis pursuit PSD", &x_bp, PALETTE[0]));
    let path = figure_path("audio_cs.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
