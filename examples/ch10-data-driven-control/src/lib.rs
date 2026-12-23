//! Shared setup for the Chapter 10 examples: the PID problem of the book's
//! genetic-algorithm example (Sec. 10.2, Code 10.1) and plotting helpers.

use std::path::PathBuf;

use skeg_lab::control::{TransferFunction, step};
use skeg_lab::plot::plotters::style::RGBColor;

/// Simulation step of Code 10.1 (s).
pub const PID_DT: f64 = 0.001;
/// Simulation length of Code 10.1 (s).
pub const PID_T_FINAL: f64 = 20.0;
/// Tracking-error weight `Q` of the LQR-style cost.
pub const PID_Q: f64 = 1.0;
/// Control-effort weight `R` of the LQR-style cost.
pub const PID_R: f64 = 0.001;

/// The plant `G(s) = 1 / (s (s² + s + 1))` (Code 10.2).
///
/// # Panics
///
/// Never: the coefficients are constant and valid.
pub fn plant() -> TransferFunction {
    TransferFunction::new(&[1.0], &[1.0, 1.0, 1.0, 0.0]).expect("constant plant")
}

/// `K(s) = KP + KI / s + KD s / (1 + 0.001 s)`: PID with the derivative rolled
/// off at 1000 rad/s, as in Code 10.1.
///
/// With `KI = 0` the integral term is left out rather than added as `0/s`, which
/// would leave a pole at `s = 0` cancelled by a zero and make a stable PD loop
/// look marginally stable.
///
/// # Panics
///
/// Never: the denominators are nonzero.
pub fn pid(kp: f64, ki: f64, kd: f64) -> TransferFunction {
    let derivative = TransferFunction::new(&[kd, 0.0], &[0.001, 1.0]).expect("nonzero denominator");
    let pd = &TransferFunction::gain(kp) + &derivative;
    if ki.abs() > 0.0 {
        let integral = TransferFunction::new(&[ki], &[1.0, 0.0]).expect("nonzero denominator");
        &pd + &integral
    } else {
        pd
    }
}

/// Unit-step response of the PID loop around [`plant`].
#[derive(Clone, Debug)]
pub struct PidResponse {
    /// Sample times `0, dt, …, 20`.
    pub t: Vec<f64>,
    /// Output `y`.
    pub y: Vec<f64>,
    /// Control signal `u = K (1 − y)`.
    pub u: Vec<f64>,
    /// Running cost `∫₀ᵗ Q (1 − y)² + R u² dτ` (rectangle rule, like Code 10.1).
    pub cost: Vec<f64>,
}

impl PidResponse {
    /// Total cost `J` (`+∞` if the loop is unstable or the response overflows).
    pub fn total_cost(&self) -> f64 {
        match self.cost.last() {
            Some(&j) if j.is_finite() => j,
            _ => f64::INFINITY,
        }
    }
}

/// Step response of the closed loop `KG / (1 + KG)` and its control signal
/// `K / (1 + KG)` for PID gains `[KP, KI, KD]`, sampled every [`PID_DT`] up to
/// [`PID_T_FINAL`] (zero-order hold, exact for a step).
///
/// # Errors
///
/// If a transfer function has no state-space realization (cannot happen for
/// these proper loops).
pub fn pid_response(gains: &[f64]) -> skeg_lab::Result<PidResponse> {
    let k = pid(gains[0], gains[1], gains[2]);
    let g = plant();
    let closed = (&k * &g).feedback(&TransferFunction::gain(1.0));
    let effort = k.feedback(&g);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "20000.0 exactly"
    )]
    let n = (PID_T_FINAL / PID_DT).round() as usize + 1;
    let y = step(&closed.to_ss()?, 0, PID_DT, n)?.output(0);
    let u = step(&effort.to_ss()?, 0, PID_DT, n)?.output(0);
    #[expect(clippy::cast_precision_loss, reason = "20001 samples")]
    let t: Vec<f64> = (0..n).map(|i| i as f64 * PID_DT).collect();
    let cost = y
        .iter()
        .zip(&u)
        .scan(0.0, |acc, (y, u)| {
            *acc += PID_DT * (PID_Q * (1.0 - y).powi(2) + PID_R * u * u);
            Some(*acc)
        })
        .collect();
    Ok(PidResponse { t, y, u, cost })
}

/// Whether the PID loop around [`plant`] is stable (all closed-loop poles in
/// the open left half-plane).
pub fn pid_is_stable(gains: &[f64]) -> bool {
    let closed =
        (&pid(gains[0], gains[1], gains[2]) * &plant()).feedback(&TransferFunction::gain(1.0));
    closed.is_stable().unwrap_or(false)
}

/// Cost `J` of Code 10.1 for gains `[KP, KI, KD]`; `+∞` for unstable loops,
/// whose cost over the finite horizon would otherwise be merely large.
pub fn pid_cost(gains: &[f64]) -> f64 {
    if !pid_is_stable(gains) {
        return f64::INFINITY;
    }
    pid_response(gains).map_or(f64::INFINITY, |r| r.total_cost())
}

/// Output figure path under `output/ch10/`.
pub fn figure_path(name: &str) -> PathBuf {
    skeg_lab_examples::output_path("ch10", &format!("{name}.png"))
}

/// Red (`frac = 0`, early generations) to blue (`frac = 1`, late), the color
/// ramp of Figs. 10.12–10.15.
pub fn red_to_blue(frac: f64) -> RGBColor {
    let f = frac.clamp(0.0, 1.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 0..=255"
    )]
    let mix = |a: f64, b: f64| (a + (b - a) * f).round().clamp(0.0, 255.0) as u8;
    RGBColor(mix(215.0, 25.0), mix(40.0, 80.0), mix(30.0, 200.0))
}
