//! Real-time simulation of the nonlinear cart-pendulum under open-loop, LQR or
//! LQG control, with random disturbances, sensor noise, pushes and an optional
//! actuator force limit.
//!
//! Plant and Kalman filter are integrated together with fixed-step RK4. Random
//! inputs are drawn once per step and held over it.

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::fmt;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;
use skeg_lab::MatRef;
use skeg_lab::dynamics::systems::CartPendulum;
use skeg_lab::dynamics::{Dynamics, rk4_step};

/// Integration step (s).
pub const DT: f64 = 1e-3;
/// History sampling interval (s).
pub const SAMPLE_EVERY: f64 = 0.01;
/// How much history to keep (s).
pub const HISTORY_SECONDS: f64 = 20.0;
/// The upright fixed point (cart at the origin).
pub const UPRIGHT: [f64; 4] = [0.0, 0.0, PI, 0.0];

/// How the cart force is chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// No feedback: only pushes act on the cart.
    OpenLoop,
    /// LQR on the true, noise-free state.
    #[default]
    FullState,
    /// LQR on the Kalman filter's estimate from the selected noisy sensors.
    Lqg,
}

impl Mode {
    /// Every mode, in display order.
    pub const ALL: [Self; 3] = [Self::OpenLoop, Self::FullState, Self::Lqg];

    /// Short label for the UI.
    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenLoop => "Open loop",
            Self::FullState => "LQR (full state)",
            Self::Lqg => "LQG (Kalman + LQR)",
        }
    }
}

/// The controller the simulation runs with, borrowing the designed matrices.
#[derive(Clone, Copy, Debug)]
pub enum Controller<'a> {
    /// No feedback.
    OpenLoop,
    /// `u = −K (x − x_ref)` on the true state.
    FullState {
        /// LQR gain, `1 × 4`.
        k: MatRef<'a>,
    },
    /// `u = −K (ẑ − z_ref)` with a Kalman filter on the linear model `(A, B, C)`.
    Lqg {
        /// Design model `A`.
        a: MatRef<'a>,
        /// Design model `B`.
        b: MatRef<'a>,
        /// LQR gain, `1 × 4`.
        k: MatRef<'a>,
        /// Measurement matrix, `p × 4`.
        c: MatRef<'a>,
        /// Kalman gain, `4 × p`.
        kf: MatRef<'a>,
    },
}

/// Exogenous conditions: what the world does to the system.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Environment {
    /// Target cart position (m).
    pub reference: f64,
    /// Standard deviation of the random disturbance added to each state derivative.
    pub disturbance_sd: f64,
    /// Standard deviation of the sensor noise on each measurement.
    pub noise_sd: f64,
    /// External force on the cart (N), e.g. from a push.
    pub push: f64,
    /// Actuator limit `|u| ≤ F` (N), if any. Pushes are not limited.
    pub force_limit: Option<f64>,
}

impl Default for Environment {
    /// The book's LQG noise levels (`√0.04`, `√0.0002`) and no actuator limit.
    fn default() -> Self {
        Self {
            reference: 0.0,
            disturbance_sd: 0.2,
            noise_sd: 2e-4_f64.sqrt(),
            push: 0.0,
            force_limit: None,
        }
    }
}

/// One recorded instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// Time (s).
    pub t: f64,
    /// True state `[x, v, θ, ω]`.
    pub state: [f64; 4],
    /// Estimated state (absolute, same layout as `state`).
    pub estimate: [f64; 4],
    /// Actuator force (N).
    pub force: f64,
    /// Cart reference (m).
    pub reference: f64,
}

/// The simulation blew up (non-finite or absurdly large state) and was not advanced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Diverged;

impl fmt::Display for Diverged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("simulation diverged")
    }
}

impl std::error::Error for Diverged {}

/// The running simulation.
#[derive(Debug)]
pub struct Simulation {
    /// Physical parameters of the simulated (true) plant.
    pub plant: CartPendulum,
    state: [f64; 4],
    /// Estimate of the deviation from [`UPRIGHT`].
    estimate: [f64; 4],
    time: f64,
    force: f64,
    next_sample: f64,
    rng: StdRng,
    history: VecDeque<Sample>,
}

impl Simulation {
    /// Start at `x0` with a seeded random number generator.
    pub fn new(plant: CartPendulum, x0: [f64; 4], seed: u64) -> Self {
        let mut sim = Self {
            plant,
            state: x0,
            estimate: [0.0; 4],
            time: 0.0,
            force: 0.0,
            next_sample: 0.0,
            rng: StdRng::seed_from_u64(seed),
            history: VecDeque::with_capacity((HISTORY_SECONDS / SAMPLE_EVERY) as usize + 1),
        };
        sim.reset(x0);
        sim
    }

    /// Restart from `x0` (time, history and estimate are cleared).
    pub fn reset(&mut self, x0: [f64; 4]) {
        self.state = x0;
        self.estimate = [0.0; 4];
        self.time = 0.0;
        self.force = 0.0;
        self.next_sample = 0.0;
        self.history.clear();
    }

    /// True state `[x, v, θ, ω]`.
    pub const fn state(&self) -> [f64; 4] {
        self.state
    }

    /// Kalman estimate in absolute coordinates (only meaningful in LQG mode).
    pub fn estimate(&self) -> [f64; 4] {
        std::array::from_fn(|i| self.estimate[i] + UPRIGHT[i])
    }

    /// Simulated time (s).
    pub const fn time(&self) -> f64 {
        self.time
    }

    /// Most recent actuator force (N).
    pub const fn force(&self) -> f64 {
        self.force
    }

    /// Recorded samples, oldest first, covering the last [`HISTORY_SECONDS`].
    pub const fn history(&self) -> &VecDeque<Sample> {
        &self.history
    }

    /// Pendulum angle from upright, wrapped to `(−π, π]`.
    pub fn tilt(&self) -> f64 {
        wrap_angle(self.state[2] - PI)
    }

    /// Whether the pendulum is within 0.5 rad (about 30°) of upright.
    pub fn is_upright(&self) -> bool {
        self.tilt().abs() < 0.5
    }

    /// Advance by `duration` seconds in steps of [`DT`].
    ///
    /// # Errors
    ///
    /// [`Diverged`] if the state becomes non-finite; the state before the bad
    /// step is kept.
    pub fn advance(
        &mut self,
        ctrl: &Controller<'_>,
        env: &Environment,
        duration: f64,
    ) -> Result<(), Diverged> {
        let steps = (duration / DT).round() as usize;
        (0..steps).try_for_each(|_| self.step(ctrl, env))
    }

    /// Advance one step of [`DT`].
    ///
    /// # Errors
    ///
    /// [`Diverged`] if the state becomes non-finite or larger than `10⁶`.
    pub fn step(&mut self, ctrl: &Controller<'_>, env: &Environment) -> Result<(), Diverged> {
        let w_d: [f64; 4] = std::array::from_fn(|_| env.disturbance_sd * self.randn());
        let p = match ctrl {
            Controller::Lqg { c, .. } => c.nrows(),
            Controller::OpenLoop | Controller::FullState { .. } => 0,
        };
        let w_n: Vec<f64> = (0..p).map(|_| env.noise_sd * self.randn()).collect();

        let loop_dynamics = ClosedLoop {
            plant: &self.plant,
            ctrl,
            env,
            w_d,
            w_n: &w_n,
        };
        let s0: Vec<f64> = self.state.iter().chain(&self.estimate).copied().collect();
        self.force = loop_dynamics.actuator(&self.state, &self.estimate);
        let s1 = rk4_step(&loop_dynamics, self.time, &s0, &[], DT);
        if s1.iter().any(|v| !v.is_finite() || v.abs() > 1e6) {
            return Err(Diverged);
        }

        self.state.copy_from_slice(&s1[..4]);
        if matches!(ctrl, Controller::Lqg { .. }) {
            self.estimate.copy_from_slice(&s1[4..]);
        } else {
            // Keep the estimate synced so switching to LQG starts from the truth.
            self.estimate = std::array::from_fn(|i| self.state[i] - UPRIGHT[i]);
        }
        self.time += DT;
        if self.time >= self.next_sample {
            self.record(env.reference);
            self.next_sample += SAMPLE_EVERY;
        }
        Ok(())
    }

    fn record(&mut self, reference: f64) {
        let sample = Sample {
            t: self.time,
            state: self.state,
            estimate: self.estimate(),
            force: self.force,
            reference,
        };
        self.history.push_back(sample);
        while self
            .history
            .front()
            .is_some_and(|s| s.t < self.time - HISTORY_SECONDS)
        {
            self.history.pop_front();
        }
    }

    fn randn(&mut self) -> f64 {
        self.rng.sample(StandardNormal)
    }
}

/// Wrap an angle to `(−π, π]`.
pub fn wrap_angle(a: f64) -> f64 {
    let w = (a + PI).rem_euclid(2.0 * PI) - PI;
    if w <= -PI { w + 2.0 * PI } else { w }
}

/// Plant + estimator as one 8-state system, with this step's random inputs frozen.
struct ClosedLoop<'a> {
    plant: &'a CartPendulum,
    ctrl: &'a Controller<'a>,
    env: &'a Environment,
    w_d: [f64; 4],
    w_n: &'a [f64],
}

impl ClosedLoop<'_> {
    /// Commanded force after the actuator limit.
    fn actuator(&self, x: &[f64], zhat: &[f64]) -> f64 {
        let u = match *self.ctrl {
            Controller::OpenLoop => 0.0,
            Controller::FullState { k } => {
                let err = [x[0] - self.env.reference, x[1], wrap_angle(x[2] - PI), x[3]];
                -dot_row(k, &err)
            }
            Controller::Lqg { k, .. } => {
                let err = [zhat[0] - self.env.reference, zhat[1], zhat[2], zhat[3]];
                -dot_row(k, &err)
            }
        };
        self.env.force_limit.map_or(u, |f| u.clamp(-f, f))
    }
}

impl Dynamics for ClosedLoop<'_> {
    fn state_dim(&self) -> usize {
        8
    }

    fn rhs(&self, t: f64, s: &[f64], _u: &[f64], ds: &mut [f64]) {
        let (x, zhat) = s.split_at(4);
        let (dx, dz) = ds.split_at_mut(4);
        let u = self.actuator(x, zhat);

        self.plant.rhs(t, x, &[u + self.env.push], dx);
        for (d, w) in dx.iter_mut().zip(self.w_d) {
            *d += w;
        }

        dz.fill(0.0);
        if let Controller::Lqg { a, b, c, kf, .. } = *self.ctrl {
            // Innovation y − Cẑ, with y = C (x − x_upright) + noise.
            let dev: [f64; 4] = std::array::from_fn(|i| x[i] - UPRIGHT[i]);
            let innovation: Vec<f64> = (0..c.nrows())
                .map(|r| {
                    dot_row(c.subrows(r, 1), &dev) + self.w_n[r] - dot_row(c.subrows(r, 1), zhat)
                })
                .collect();
            for (i, d) in dz.iter_mut().enumerate() {
                let az = dot_row(a.subrows(i, 1), zhat);
                let correction: f64 = innovation
                    .iter()
                    .enumerate()
                    .map(|(r, e)| kf[(i, r)] * e)
                    .sum();
                *d = az + b[(i, 0)] * u + correction;
            }
        }
    }
}

/// `row · v` for a `1 × n` matrix view.
fn dot_row(row: MatRef<'_>, v: &[f64]) -> f64 {
    v.iter().enumerate().map(|(j, x)| row[(0, j)] * x).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design::{Estimator, KalmanWeights, LqrWeights, Model, Regulator};

    fn start() -> [f64; 4] {
        [0.0, 0.0, PI + 0.1, 0.0]
    }

    #[test]
    fn wrap_angle_range() {
        assert!((wrap_angle(3.0 * PI) - PI).abs() < 1e-12);
        assert!((wrap_angle(-0.5) + 0.5).abs() < 1e-12);
        assert!((wrap_angle(2.0 * PI + 0.25) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn open_loop_pendulum_falls() {
        let mut sim = Simulation::new(CartPendulum::default(), start(), 1);
        sim.advance(&Controller::OpenLoop, &Environment::default(), 5.0)
            .unwrap();
        assert!(!sim.is_upright());
    }

    #[test]
    fn full_state_lqr_tracks_reference_under_noise() {
        let cart = CartPendulum::default();
        let (a, b) = Model::Exact.linearize(&cart);
        let reg = Regulator::design(a.as_ref(), b.as_ref(), &LqrWeights::default()).unwrap();
        let env = Environment {
            reference: 1.0,
            ..Environment::default()
        };
        let mut sim = Simulation::new(cart, start(), 2);
        sim.advance(&Controller::FullState { k: reg.k.as_ref() }, &env, 10.0)
            .unwrap();
        assert!(sim.is_upright());
        assert!((sim.state()[0] - 1.0).abs() < 0.3, "x = {}", sim.state()[0]);
        assert!(!sim.history().is_empty());
    }

    /// LQG with the book's weights, designed on `model`; returns whether it stays up for 10 s.
    fn lqg_stays_up(model: Model) -> bool {
        let cart = CartPendulum::default();
        let (a, b) = model.linearize(&cart);
        let reg = Regulator::design(
            a.as_ref(),
            b.as_ref(),
            &LqrWeights {
                r: 1e-6,
                ..LqrWeights::default()
            },
        )
        .unwrap();
        let est = Estimator::design(a.as_ref(), &KalmanWeights::default()).unwrap();
        let ctrl = Controller::Lqg {
            a: a.as_ref(),
            b: b.as_ref(),
            k: reg.k.as_ref(),
            c: est.c.as_ref(),
            kf: est.kf.as_ref(),
        };
        let mut sim = Simulation::new(cart, [0.0, 0.0, PI - 0.05, 0.0], 3);
        let ok = sim.advance(&ctrl, &Environment::default(), 10.0).is_ok();
        ok && sim.is_upright()
    }

    #[test]
    fn lqg_on_exact_model_balances() {
        assert!(lqg_stays_up(Model::Exact));
    }

    #[test]
    fn lqg_on_book_model_falls() {
        // The book's Eq. 8.68 sign error makes the LQG loop unstable on the real plant.
        assert!(!lqg_stays_up(Model::Book));
    }

    #[test]
    fn force_limit_is_respected() {
        let cart = CartPendulum::default();
        let (a, b) = Model::Exact.linearize(&cart);
        let reg = Regulator::design(a.as_ref(), b.as_ref(), &LqrWeights::default()).unwrap();
        let env = Environment {
            reference: 3.0,
            force_limit: Some(5.0),
            ..Environment::default()
        };
        let mut sim = Simulation::new(cart, UPRIGHT, 4);
        sim.advance(&Controller::FullState { k: reg.k.as_ref() }, &env, 1.0)
            .unwrap();
        assert!(sim.history().iter().all(|s| s.force.abs() <= 5.0 + 1e-12));
    }
}
