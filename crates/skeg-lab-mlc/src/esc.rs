//! Extremum-seeking control (Sec. 10.3, Fig. 10.16).
//!
//! The input is the current best guess plus a sinusoidal perturbation,
//! `u = û + a sin(ωt)`. The measured objective `J` is high-pass filtered to
//! remove its mean, demodulated by `sin(ωt − φ)`, and integrated into `û`:
//! averaged over a period the demodulated signal is `(a/2) ∂J/∂u cos φ`
//! (Eq. 10.28), so `û` climbs the gradient of `J`. Negate the integrator gain to
//! seek a minimum instead of a maximum.

use skeg_lab_control::SisoFilter;

/// Forward-Euler integrator `x ← x + k·dt·ξ` that outputs the updated state,
/// the integrator of the book's Code 10.4.
#[derive(Clone, Debug)]
pub struct Integrator {
    gain: f64,
    dt: f64,
    state: f64,
}

impl Integrator {
    /// Integrator with gain `gain` and time step `dt`, starting at zero.
    pub fn new(gain: f64, dt: f64) -> Self {
        Self {
            gain,
            dt,
            state: 0.0,
        }
    }
}

impl SisoFilter for Integrator {
    fn step(&mut self, xi: f64) -> f64 {
        self.state += self.gain * self.dt * xi;
        self.state
    }
}

/// An extremum-seeking controller with high-pass filter `H` and integrator
/// (or any integrator-like compensator) `I`.
#[derive(Clone, Debug)]
pub struct Esc<H, I> {
    /// Perturbation amplitude `a`.
    pub amplitude: f64,
    /// Perturbation frequency `ω` (rad/s).
    pub omega: f64,
    /// Demodulation phase lag `φ`: the demodulating sinusoid is `sin(ωt − φ)`.
    /// Set it to the phase lag of any input dynamics at `ω`.
    pub phase: f64,
    /// Starting guess, added to the integrator output: `û = u₀ + I(ξ)`.
    pub u0: f64,
    hpf: H,
    integrator: I,
}

/// One controller update: the new estimate and the input to apply next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EscStep {
    /// High-pass filtered objective.
    pub hpf: f64,
    /// Demodulated signal `ξ`.
    pub xi: f64,
    /// Best estimate `û` of the optimizing input.
    pub uhat: f64,
    /// Perturbed input `û + a sin(ωt)`.
    pub u: f64,
}

impl<H: SisoFilter, I: SisoFilter> Esc<H, I> {
    /// Controller perturbing with `amplitude · sin(omega t)`, demodulating with
    /// zero phase lag, starting from `u0`.
    ///
    /// `hpf` should already be in the state it is meant to start from, e.g. an
    /// [`Iir`](skeg_lab_control::Iir) settled on the first measurement.
    pub fn new(amplitude: f64, omega: f64, u0: f64, hpf: H, integrator: I) -> Self {
        Self {
            amplitude,
            omega,
            phase: 0.0,
            u0,
            hpf,
            integrator,
        }
    }

    /// Set the demodulation phase lag `φ`.
    #[must_use]
    pub fn with_phase(mut self, phase: f64) -> Self {
        self.phase = phase;
        self
    }

    /// Feed the objective `j` measured at time `t`; returns the updated estimate
    /// and the input to apply over the next step.
    ///
    /// As in the book's Code 10.4 the next input carries the perturbation phase
    /// of the current time `t`, a one-sample lag that vanishes as `dt → 0`.
    pub fn update(&mut self, t: f64, j: f64) -> EscStep {
        let hpf = self.hpf.step(j);
        let xi = hpf * (self.omega * t - self.phase).sin();
        let uhat = self.u0 + self.integrator.step(xi);
        let u = uhat + self.amplitude * (self.omega * t).sin();
        EscStep { hpf, xi, uhat, u }
    }
}

/// Time histories from [`esc_static`].
#[derive(Clone, Debug, Default)]
pub struct EscRun {
    /// Sample times `k·dt`.
    pub t: Vec<f64>,
    /// Input applied at each sample.
    pub u: Vec<f64>,
    /// Objective measured at each sample.
    pub j: Vec<f64>,
    /// Estimate `û` after each update.
    pub uhat: Vec<f64>,
    /// Perturbed input computed at each sample (applied at the next one).
    pub u_next: Vec<f64>,
}

/// Run `esc` against an objective with no dynamics, `J = objective(u, t)`, for
/// `steps` samples of `dt`, starting from input `esc.u0`.
///
/// This is the loop of the book's Code 10.4 (Figs. 10.18–10.19).
pub fn esc_static<H, I>(
    mut objective: impl FnMut(f64, f64) -> f64,
    esc: &mut Esc<H, I>,
    dt: f64,
    steps: usize,
) -> EscRun
where
    H: SisoFilter,
    I: SisoFilter,
{
    let mut run = EscRun::default();
    let mut u = esc.u0;
    for k in 0..steps {
        #[expect(
            clippy::cast_precision_loss,
            reason = "sample counts stay far below 2^52"
        )]
        let t = k as f64 * dt;
        let j = objective(u, t);
        let s = esc.update(t, j);
        run.t.push(t);
        run.u.push(u);
        run.j.push(j);
        run.uhat.push(s.uhat);
        run.u_next.push(s.u);
        u = s.u;
    }
    run
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_lab_control::{Band, butter};
    use std::f64::consts::TAU;

    fn quadratic_run(gain: f64, peak: f64) -> EscRun {
        let j = move |u: f64, _t: f64| 25.0 - (peak - u).powi(2);
        let dt = 1.0 / 100.0;
        let mut hpf = butter(1, 2.0 * 2.0 * dt, Band::Highpass).unwrap();
        hpf.settle(j(0.0, 0.0));
        let mut esc = Esc::new(0.2, TAU * 10.0, 0.0, hpf, Integrator::new(gain, dt));
        esc_static(j, &mut esc, dt, 1000)
    }

    #[test]
    fn climbs_to_the_maximum_of_a_quadratic() {
        let run = quadratic_run(5.0, 5.0);
        let last = *run.uhat.last().unwrap();
        assert!((last - 5.0).abs() < 0.05, "û = {last}");
    }

    #[test]
    fn negative_gain_descends_to_a_minimum() {
        // Minimizing −J is maximizing J.
        let j = |u: f64, _t: f64| (u - 3.0).powi(2);
        let dt = 1.0 / 100.0;
        let mut hpf = butter(1, 0.04, Band::Highpass).unwrap();
        hpf.settle(j(0.0, 0.0));
        let mut esc = Esc::new(0.2, TAU * 10.0, 0.0, hpf, Integrator::new(-5.0, dt));
        let run = esc_static(j, &mut esc, dt, 1500);
        let last = *run.uhat.last().unwrap();
        assert!((last - 3.0).abs() < 0.05, "û = {last}");
    }

    #[test]
    fn input_is_estimate_plus_perturbation() {
        let run = quadratic_run(5.0, 5.0);
        for k in 0..run.t.len() {
            let want = run.uhat[k] + 0.2 * (TAU * 10.0 * run.t[k]).sin();
            assert!((run.u_next[k] - want).abs() < 1e-12);
        }
        assert!(run.u[0].abs() < f64::MIN_POSITIVE);
        assert_eq!(run.u[1..], run.u_next[..run.u_next.len() - 1]);
    }
}
