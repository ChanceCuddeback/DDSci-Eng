//! ODE integration and benchmark dynamical systems used throughout the book.
//!
//! * [`integrate`]: fixed-step RK4 (simple, predictable, good for data generation).
//! * [`systems`]: Lorenz, damped pendulum, cart-pole.
//!
//! Planned: adaptive Dormand–Prince (RK45), discrete maps (logistic).

pub mod integrate;
pub mod systems;

pub use integrate::{Trajectory, rk4, rk4_step};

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
