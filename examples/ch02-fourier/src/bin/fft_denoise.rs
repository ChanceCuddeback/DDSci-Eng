//! Section 2.2: denoising with the FFT (Fig. 2.9).
//!
//! Two tones buried in strong white noise stand out clearly in the power spectrum;
//! keeping only the high-power coefficients recovers the clean signal.
//!
//! Run: `cargo run -p ch02-fourier --bin fft_denoise`

use ch02_fourier::{figure_path, randn, rng, two_tone};
use skeg_lab::plot::plotters::style::BLACK;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::spectral::{fftfreq, psd_filter};

fn main() -> anyhow::Result<()> {
    let (t, clean) = two_tone();
    let noise = randn(t.len(), &mut rng(0));
    let noisy: Vec<f64> = clean.iter().zip(&noise).map(|(c, z)| c + 2.5 * z).collect();

    let out = psd_filter(&noisy, 100.0);
    let n = t.len();
    let freqs = fftfreq(n, t[1] - t[0]);
    let rms = |a: &[f64]| {
        (a.iter()
            .zip(&clean)
            .map(|(x, c)| (x - c).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt()
    };
    println!("kept {} of {n} coefficients", out.kept);
    println!(
        "RMS error vs clean: noisy {:.3}, filtered {:.3}",
        rms(&noisy),
        rms(&out.filtered)
    );

    // First half of the spectrum, skipping DC (as the notebook's L = 1..n/2).
    let half = 1..n / 2;
    let fpos = &freqs[half.clone()];
    let window = 0..250; // first quarter second, so the waveform is visible
    let tw = &t[window.clone()];

    let path = figure_path("fft_denoise.png");
    Figure::new(3, 1)
        .panel_size(900, 330)
        .panel(
            LinePlot::new()
                .title("Noisy signal")
                .x_label("t (s)")
                .series(
                    Series::line(tw, &noisy[window.clone()])
                        .label("noisy")
                        .width(1),
                )
                .series(
                    Series::line(tw, &clean[window.clone()])
                        .label("clean")
                        .color(BLACK),
                ),
        )
        .panel(
            LinePlot::new()
                .title("Filtered signal")
                .x_label("t (s)")
                .series(
                    Series::line(tw, &clean[window.clone()])
                        .label("clean")
                        .color(BLACK),
                )
                .series(
                    Series::line(tw, &out.filtered[window])
                        .label("filtered")
                        .dashed(),
                ),
        )
        .panel(
            LinePlot::new()
                .title("Power spectral density")
                .x_label("frequency (Hz)")
                .series(
                    Series::line(fpos, &out.psd[half.clone()])
                        .label("noisy")
                        .width(1),
                )
                .series(Series::line(fpos, &out.psd_filtered[half]).label("kept (PSD > 100)")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
