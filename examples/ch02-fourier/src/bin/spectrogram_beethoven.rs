//! Section 2.4: spectrogram of the opening of Beethoven's Fifth Symphony (Fig. 2.18).
//!
//! Uses `DATA/beethoven_40sec.mat` (the notebook's alternative to decoding the mp3).
//!
//! Run: `cargo run -p ch02-fourier --bin spectrogram_beethoven`

use ch02_fourier::{figure_path, load_beethoven, spectrogram_image};
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::spectral::spectrogram;

fn main() -> anyhow::Result<()> {
    let (fs, y) = load_beethoven()?;
    println!(
        "{} samples at {fs} Hz ({:.1} s)",
        y.len(),
        y.len() as f64 / fs
    );
    let s = skeg_lab_examples::timed("spectrogram", || spectrogram(&y, fs, 8192, 2048));
    println!(
        "{} segments x {} frequencies",
        s.power.ncols(),
        s.power.nrows()
    );

    // Thin the waveform for plotting.
    let k = 40;
    let t: Vec<f64> = (0..y.len()).step_by(k).map(|i| i as f64 / fs).collect();
    let yk: Vec<f64> = y.iter().step_by(k).copied().collect();

    let path = figure_path("spectrogram_beethoven.png");
    Figure::new(2, 1)
        .panel_size(1000, 380)
        .panel(
            LinePlot::new()
                .title("Beethoven's Fifth, first 40 s")
                .x_label("t (s)")
                .series(Series::line(&t, &yk).width(1)),
        )
        .panel(
            spectrogram_image(&s, 2000.0, 80.0)
                .title("Spectrogram (dB): 0-2 kHz upward, 0-40 s across"),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
