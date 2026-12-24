//! Finds the best of many possibilities, again and again, while something is running.
//!
//! - [`Mpc`] plans ahead and steers something along its plan, within limits. (Model predictive control.)
//! - [`Panoc`] finds the lowest point of any smooth function, with limits on its inputs.
//! - [`Number`] lets you write a model once. The solver works out all slopes by itself.
//! - [`sets`] has shapes for what is allowed.

mod limits;
mod mpc;
mod number;
mod panoc;
pub mod sets;

pub use limits::{Limit, Status};
pub use mpc::{Decision, Mpc, MpcState, Shooting, Task};
pub use number::{Number, Slope};
pub use panoc::{Objective, Panoc, Progress};
