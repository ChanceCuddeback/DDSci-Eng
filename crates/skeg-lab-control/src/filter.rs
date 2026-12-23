//! Sample-by-sample filters for real-time loops (extremum-seeking control, Ch. 10).
//!
//! * [`SisoFilter`]: anything that maps one input sample to one output sample.
//! * [`Iir`]: a digital IIR filter `b(z⁻¹) / a(z⁻¹)` in direct form I, with
//!   Butterworth designs from [`butter`] (matching `scipy.signal.butter`).
//! * [`DiscreteFilter`]: a SISO [`Discrete`] state-space model run one step at a
//!   time, e.g. a continuous transfer function discretized with [`c2d`](crate::c2d).

use std::collections::VecDeque;
use std::f64::consts::PI;

use skeg_lab_core::{C64, Error, Result};

use crate::Discrete;
use crate::poly;

/// A causal single-input single-output filter advanced one sample at a time.
pub trait SisoFilter {
    /// Feed input sample `x` and return the output at the same instant.
    fn step(&mut self, x: f64) -> f64;

    /// Filter a whole signal from the current state.
    fn filter(&mut self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&v| self.step(v)).collect()
    }
}

/// Passband of a [`butter`] design.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Band {
    /// Pass frequencies below the cutoff.
    Lowpass,
    /// Pass frequencies above the cutoff.
    Highpass,
}

/// Digital IIR filter
/// `a₀ y[k] = b₀ x[k] + … + b_M x[k−M] − a₁ y[k−1] − … − a_N y[k−N]`,
/// stored normalized to `a₀ = 1` (direct form I, like `scipy.signal.lfilter`).
#[derive(Clone, Debug)]
pub struct Iir {
    b: Vec<f64>,
    a: Vec<f64>,
    /// Past inputs, most recent first: `x[k−1], x[k−2], …`.
    xs: VecDeque<f64>,
    /// Past outputs, most recent first.
    ys: VecDeque<f64>,
}

impl Iir {
    /// Filter with numerator `b` and denominator `a` (coefficients of `z⁰, z⁻¹, …`),
    /// starting from rest.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if either is empty or `a₀ = 0`.
    pub fn new(b: &[f64], a: &[f64]) -> Result<Self> {
        let a0 = a.first().copied().unwrap_or(0.0);
        if b.is_empty() || a0 == 0.0 {
            return Err(Error::InvalidArgument(
                "Iir::new: need a nonempty numerator and a₀ ≠ 0".into(),
            ));
        }
        let b: Vec<f64> = b.iter().map(|v| v / a0).collect();
        let a: Vec<f64> = a.iter().map(|v| v / a0).collect();
        Ok(Self {
            xs: VecDeque::from(vec![0.0; b.len() - 1]),
            ys: VecDeque::from(vec![0.0; a.len() - 1]),
            b,
            a,
        })
    }

    /// Numerator coefficients (normalized so `a₀ = 1`).
    pub fn b(&self) -> &[f64] {
        &self.b
    }

    /// Denominator coefficients, `a₀ = 1`.
    pub fn a(&self) -> &[f64] {
        &self.a
    }

    /// Gain at DC, `Σb / Σa`.
    pub fn dc_gain(&self) -> f64 {
        self.b.iter().sum::<f64>() / self.a.iter().sum::<f64>()
    }

    /// Put the filter in steady state for a constant input `x0` that has been
    /// applied forever: past inputs `x0`, past outputs `dc_gain · x0`.
    ///
    /// For a high-pass filter this means past outputs of zero, which is how the
    /// book's extremum-seeking code (Code 10.4) starts its filter.
    pub fn settle(&mut self, x0: f64) {
        let y0 = self.dc_gain() * x0;
        self.xs.iter_mut().for_each(|v| *v = x0);
        self.ys.iter_mut().for_each(|v| *v = y0);
    }
}

impl SisoFilter for Iir {
    fn step(&mut self, x: f64) -> f64 {
        let past_in: f64 = self.b[1..].iter().zip(&self.xs).map(|(b, v)| b * v).sum();
        let past_out: f64 = self.a[1..].iter().zip(&self.ys).map(|(a, v)| a * v).sum();
        let y = self.b[0] * x + past_in - past_out;
        if !self.xs.is_empty() {
            self.xs.pop_back();
            self.xs.push_front(x);
        }
        if !self.ys.is_empty() {
            self.ys.pop_back();
            self.ys.push_front(y);
        }
        y
    }
}

/// Digital Butterworth filter of order `order` with cutoff `wn` as a fraction
/// of the Nyquist frequency (`0 < wn < 1`), like `scipy.signal.butter(order, wn,
/// band)` and MATLAB's `butter`.
///
/// Designed as SciPy does: analog prototype poles on the unit circle, the
/// lowpass/highpass transform at the prewarped cutoff `4 tan(π wn / 2)`, then the
/// bilinear transform with `fs = 2`.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if `order` is zero or `wn` is outside `(0, 1)`.
pub fn butter(order: usize, wn: f64, band: Band) -> Result<Iir> {
    if order == 0 || !(wn > 0.0 && wn < 1.0) {
        return Err(Error::InvalidArgument(format!(
            "butter: need order ≥ 1 and 0 < wn < 1, got order {order}, wn {wn}"
        )));
    }
    #[expect(clippy::cast_precision_loss, reason = "filter orders are tiny")]
    let n = order as f64;
    // Analog prototype: p_k = −exp(iπ m / 2n) for m = −n+1, −n+3, …, n−1.
    let proto: Vec<C64> = (0..order)
        .map(|k| {
            #[expect(clippy::cast_precision_loss, reason = "filter orders are tiny")]
            let m = 2.0 * k as f64 - n + 1.0;
            -C64::from_polar(1.0, PI * m / (2.0 * n))
        })
        .collect();
    let fs2 = 4.0; // 2·fs with fs = 2 (frequencies normalized to Nyquist)
    let warped = fs2 * (PI * wn / 2.0).tan();
    // Analog zeros, poles and gain after the band transform.
    let (zeros, poles, gain): (Vec<C64>, Vec<C64>, f64) = match band {
        Band::Lowpass => (
            Vec::new(),
            proto.iter().map(|p| p * warped).collect(),
            warped.powi(i32::try_from(order).unwrap_or(i32::MAX)),
        ),
        Band::Highpass => {
            let prod: C64 = proto.iter().map(|p| -p).product();
            (
                vec![C64::new(0.0, 0.0); order],
                proto.iter().map(|p| warped / p).collect(),
                1.0 / prod.re,
            )
        }
    };
    // Bilinear transform s = fs2 (z − 1)/(z + 1); zeros at infinity map to z = −1.
    let bilinear = |s: &C64| (fs2 + s) / (fs2 - s);
    let mut zd: Vec<C64> = zeros.iter().map(bilinear).collect();
    zd.resize(order, C64::new(-1.0, 0.0));
    let pd: Vec<C64> = poles.iter().map(bilinear).collect();
    let num: C64 = zeros.iter().map(|z| fs2 - z).product();
    let den: C64 = poles.iter().map(|p| fs2 - p).product();
    let k = gain * (num / den).re;
    let b: Vec<f64> = poly::from_roots(&zd).iter().map(|c| k * c).collect();
    Iir::new(&b, &poly::from_roots(&pd))
}

/// A SISO [`Discrete`] model stepped one sample at a time:
/// `y[k] = C x[k] + D u[k]`, then `x[k+1] = A x[k] + B u[k]`.
#[derive(Clone, Debug)]
pub struct DiscreteFilter {
    sys: Discrete,
    x: Vec<f64>,
}

impl DiscreteFilter {
    /// Start `sys` from rest.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] if `sys` is not single-input single-output.
    pub fn new(sys: Discrete) -> Result<Self> {
        if sys.n_inputs() != 1 || sys.n_outputs() != 1 {
            return Err(Error::Dimension(format!(
                "DiscreteFilter: need a SISO model, got {} inputs and {} outputs",
                sys.n_inputs(),
                sys.n_outputs()
            )));
        }
        let x = vec![0.0; sys.n_states()];
        Ok(Self { sys, x })
    }

    /// Current state.
    pub fn state(&self) -> &[f64] {
        &self.x
    }
}

impl SisoFilter for DiscreteFilter {
    fn step(&mut self, u: f64) -> f64 {
        let n = self.x.len();
        let s = &self.sys;
        let y = (0..n).map(|j| s.c[(0, j)] * self.x[j]).sum::<f64>() + s.d[(0, 0)] * u;
        let next: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| s.a[(i, j)] * self.x[j]).sum::<f64>() + s.b[(i, 0)] * u)
            .collect();
        self.x = next;
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TransferFunction, c2d};
    use approx::assert_relative_eq;

    #[test]
    fn first_order_butterworth_matches_closed_form() {
        // Bilinear transform of ω/(s + ω) (lowpass) and s/(s + ω) (highpass) with
        // ω = 4 tan(π wn / 2): c = tan(π wn / 2).
        let wn = 0.3;
        let c = (PI * wn / 2.0).tan();
        let lp = butter(1, wn, Band::Lowpass).unwrap();
        let hp = butter(1, wn, Band::Highpass).unwrap();
        let a1 = (c - 1.0) / (c + 1.0);
        for (got, want) in [
            (lp.b(), [c / (1.0 + c), c / (1.0 + c)]),
            (hp.b(), [1.0 / (1.0 + c), -1.0 / (1.0 + c)]),
            (lp.a(), [1.0, a1]),
            (hp.a(), [1.0, a1]),
        ] {
            for (g, w) in got.iter().zip(want) {
                assert_relative_eq!(*g, w, epsilon = 1e-15);
            }
        }
    }

    #[test]
    fn butterworth_gains_at_dc_cutoff_and_nyquist() {
        // |H| = 1 in the passband edge (DC or Nyquist), 1/√2 at the cutoff, for
        // every order.
        let wn: f64 = 0.2;
        for order in 1..=6 {
            for band in [Band::Lowpass, Band::Highpass] {
                let f = butter(order, wn, band).unwrap();
                let h = |w: f64| {
                    let z = C64::from_polar(1.0, -w);
                    let ev = |c: &[f64]| {
                        c.iter()
                            .rev()
                            .fold(C64::new(0.0, 0.0), |acc, v| acc * z + v)
                    };
                    (ev(f.b()) / ev(f.a())).norm()
                };
                let (pass, stop) = match band {
                    Band::Lowpass => (0.0, PI),
                    Band::Highpass => (PI, 0.0),
                };
                assert_relative_eq!(h(pass), 1.0, epsilon = 1e-12);
                assert_relative_eq!(h(PI * wn), std::f64::consts::FRAC_1_SQRT_2, epsilon = 1e-12);
                assert!(
                    h(stop) < 1e-12,
                    "order {order} {band:?}: stopband {}",
                    h(stop)
                );
            }
        }
    }

    #[test]
    fn settled_highpass_ignores_a_constant_input() {
        let mut f = butter(2, 0.1, Band::Highpass).unwrap();
        f.settle(7.0);
        for _ in 0..5 {
            assert!(f.step(7.0).abs() < 1e-12);
        }
    }

    #[test]
    fn iir_matches_hand_rolled_difference_equation() {
        // y[k] = 0.5 x[k] + 0.25 x[k−1] + 0.9 y[k−1]
        let mut f = Iir::new(&[1.0, 0.5], &[2.0, -1.8]).unwrap();
        let x = [1.0, -2.0, 3.0, 0.5];
        let mut y_prev = 0.0;
        let mut x_prev = 0.0;
        for &v in &x {
            let want = 0.5 * v + 0.25 * x_prev + 0.9 * y_prev;
            assert_relative_eq!(f.step(v), want, epsilon = 1e-15);
            (x_prev, y_prev) = (v, want);
        }
    }

    #[test]
    fn discrete_filter_steps_like_simulate() {
        let g = TransferFunction::new(&[1.0, 2.0], &[1.0, 3.0, 2.0]).unwrap();
        let d = c2d(&g.to_ss().unwrap(), 0.1);
        let u: Vec<f64> = (0..20).map(|k| (f64::from(k) * 0.7).sin()).collect();
        let want = d
            .simulate(
                skeg_lab_core::Mat::from_fn(1, u.len(), |_, k| u[k]).as_ref(),
                &[0.0, 0.0],
            )
            .unwrap()
            .output(0);
        let got = DiscreteFilter::new(d).unwrap().filter(&u);
        for (g, w) in got.iter().zip(&want) {
            assert_relative_eq!(*g, w, epsilon = 1e-12);
        }
    }
}
