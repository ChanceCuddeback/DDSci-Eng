//! Short-time Fourier transform and spectrograms (Section 2.4).

use std::f64::consts::PI;

use rustfft::FftPlanner;
use skeg_lab_core::{C64, Mat};

/// Symmetric Hann window of length `n` (`np.hanning`): zero at both ends.
pub fn hann(n: usize) -> Vec<f64> {
    match n {
        0 => vec![],
        1 => vec![1.0],
        _ => (0..n)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos())
            .collect(),
    }
}

/// A one-sided power spectrogram.
#[derive(Clone, Debug)]
pub struct Spectrogram {
    /// Power spectral density, `frequencies × segments`.
    pub power: Mat,
    /// Frequency of each row, from 0 to the Nyquist frequency.
    pub freqs: Vec<f64>,
    /// Center time of each column.
    pub times: Vec<f64>,
}

impl Spectrogram {
    /// `10 log₁₀(power)` in dB (floored at −300 dB), the scale `plt.specgram` shows.
    pub fn decibels(&self) -> Mat {
        let p = &self.power;
        Mat::from_fn(p.nrows(), p.ncols(), |i, j| {
            10.0 * p[(i, j)].max(1e-30).log10()
        })
    }
}

/// Spectrogram of a real signal sampled at `fs`, using Hann-windowed segments of
/// `nfft` samples that overlap by `noverlap` (Gabor transform, Eq. 2.67, with a
/// Hann rather than Gaussian window).
///
/// Matches `matplotlib.mlab.specgram` (and so `plt.specgram`) with its defaults: no
/// detrending, one-sided spectrum with non-DC, non-Nyquist bins doubled, scaled to a
/// density by `1 / (fs Σ w²)`.
///
/// # Panics
///
/// If `noverlap >= nfft`, or `x` is shorter than `nfft`.
pub fn spectrogram(x: &[f64], fs: f64, nfft: usize, noverlap: usize) -> Spectrogram {
    assert!(noverlap < nfft, "noverlap must be less than nfft");
    assert!(x.len() >= nfft, "signal shorter than one segment");
    let step = nfft - noverlap;
    let segments = (x.len() - noverlap) / step;
    let nfreq = nfft / 2 + 1;
    let window = hann(nfft);
    let scale = 1.0 / (fs * window.iter().map(|w| w * w).sum::<f64>());
    let plan = FftPlanner::new().plan_fft_forward(nfft);

    let mut power = Mat::zeros(nfreq, segments);
    let mut buf = vec![C64::new(0.0, 0.0); nfft];
    for s in 0..segments {
        let seg = &x[s * step..s * step + nfft];
        for ((b, &v), &w) in buf.iter_mut().zip(seg).zip(&window) {
            *b = C64::new(v * w, 0.0);
        }
        plan.process(&mut buf);
        for (k, c) in buf.iter().take(nfreq).enumerate() {
            // One-sided: fold negative frequencies onto positive, except DC and
            // (for even nfft) Nyquist, which have no partner.
            let edge = k == 0 || (nfft % 2 == 0 && k == nfreq - 1);
            let fold = if edge { 1.0 } else { 2.0 };
            power[(k, s)] = fold * c.norm_sqr() * scale;
        }
    }
    let freqs = (0..nfreq).map(|k| k as f64 * fs / nfft as f64).collect();
    let times = (0..segments)
        .map(|s| (s * step) as f64 / fs + nfft as f64 / 2.0 / fs)
        .collect();
    Spectrogram {
        power,
        freqs,
        times,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn hann_matches_numpy() {
        let w = hann(5);
        for (a, b) in w.iter().zip(&[0.0, 0.5, 1.0, 0.5, 0.0]) {
            assert_relative_eq!(a, b, epsilon = 1e-15);
        }
    }

    #[test]
    fn tone_peaks_at_its_frequency() {
        let fs = 1000.0;
        let x: Vec<f64> = (0..4000)
            .map(|i| (2.0 * PI * 125.0 * f64::from(i) / fs).sin())
            .collect();
        let s = spectrogram(&x, fs, 256, 128);
        assert_eq!(s.power.ncols(), (4000 - 128) / 128);
        assert_eq!(s.power.nrows(), 129);
        let col = 5;
        let peak = (0..s.power.nrows())
            .max_by(|&a, &b| s.power[(a, col)].total_cmp(&s.power[(b, col)]))
            .unwrap();
        assert_relative_eq!(s.freqs[peak], 125.0, epsilon = 1e-12);
        assert_relative_eq!(s.times[0], 0.128, epsilon = 1e-12);
    }
}
