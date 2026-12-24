//! Section 2.4: spectrogram of a quadratic chirp (Fig. 2.17).
//!
//! The plain FFT shows which frequencies occur but not when; the short-time
//! transform recovers the instantaneous frequency `f(t) = 50 + 200 t²/4` Hz.
//!
//! Run: `cargo run -p ch02-fourier --bin spectrogram_chirp`

use ch02_fourier::{figure_path, quadratic_chirp, spectrogram_image};
use skeg_lab::core::grid::arange;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::spectral::{fftfreq, psd, spectrogram};

fn main() -> anyhow::Result<()> {
    let (fs, x) = quadratic_chirp();
    let s = spectrogram(&x, fs, 128, 120);
    println!(
        "{} segments x {} frequencies (Δf = {:.2} Hz, hop = {:.1} ms)",
        s.power.ncols(),
        s.power.nrows(),
        s.freqs[1],
        (s.times[1] - s.times[0]) * 1e3
    );
    // Ridge of the spectrogram vs the true instantaneous frequency f0 + (f1-f0) t²/t1².
    for &j in &[0, s.times.len() / 2, s.times.len() - 1] {
        let k = (0..s.power.nrows())
            .max_by(|&a, &b| s.power[(a, j)].total_cmp(&s.power[(b, j)]))
            .unwrap_or(0);
        let t = s.times[j];
        println!(
            "t = {t:.3} s: peak at {:.1} Hz, true {:.1} Hz",
            s.freqs[k],
            50.0 + 200.0 * t * t / 4.0
        );
    }

    let t = arange(0.0, 2.0, 1.0 / fs);
    let n = x.len();
    let freqs = fftfreq(n, 1.0 / fs);
    let p = psd(&x);
    let path = figure_path("spectrogram_chirp.png");
    Figure::new(3, 1)
        .panel_size(900, 330)
        .panel(
            LinePlot::new()
                .title("Quadratic chirp (first 0.25 s)")
                .x_label("t (s)")
                .series(Series::line(&t[..250], &x[..250]).width(1)),
        )
        .panel(
            LinePlot::new()
                .title("Power spectrum of the whole signal: frequencies, but not when")
                .x_label("frequency (Hz)")
                .series(Series::line(&freqs[1..n / 2], &p[1..n / 2]).width(1)),
        )
        .panel(spectrogram_image(&s, 500.0, 60.0).title(format!(
            "Spectrogram (dB): 0-500 Hz upward, t = {:.2}-{:.2} s across",
            s.times[0],
            s.times[s.times.len() - 1]
        )))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
