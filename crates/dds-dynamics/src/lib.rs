//! ODE integration and benchmark dynamical systems used throughout the book.
//!
//! * [`integrate`]: fixed-step RK4 (simple, predictable, good for data generation).
//! * [`linearize()`]: numerical Jacobians about an operating point.
//! * [`systems`]: Lorenz, damped pendulum, cart-pole; the logistic map
//!   ([`systems::logistic`], Sec. 7.1) and the slow-manifold system of the Koopman
//!   example ([`systems::SlowManifold`], Sec. 7.4).
//!
//! Planned: adaptive Dormand–Prince (RK45).

pub mod integrate;
pub mod linearize;
pub mod systems;

pub use integrate::{Trajectory, rk4, rk4_controlled, rk4_step};
pub use linearize::linearize;

/// A continuous-time system `ẋ = f(t, x, u)`.
pub trait Dynamics {
    /// State dimension.
    fn state_dim(&self) -> usize;
    /// Input dimension (0 for autonomous systems).
    fn input_dim(&self) -> usize {
        0
    }
    /// Write `f(t, x, u)` into `dx`.
    fn rhs(&self, t: f64, x: &[f64], u: &[f64], dx: &mut [f64]);
}
