//! Finds the best of many possibilities, again and again, while something is running.
//!
//! - [`Mpc`] plans ahead and steers something along its plan, within limits. (Model predictive control.)
//! - [`Optimizer`] finds the best choice for anything else that you can write as a cost with limits.
//! - [`Panoc`] is the solver behind them, for a cost whose slopes you work out yourself.
//! - [`Plan`] is what a fast loop follows while a slow one plans on.
//! - [`Number`] lets you write a model once. The solver works out all slopes by itself.
//! - [`sets`] has shapes for what is allowed.

mod limits;
mod mhe;
mod mpc;
mod number;
mod panoc;
mod plan;
mod problem;
pub mod sets;

pub use limits::{Limit, Status};
pub use mhe::{Belief, Mhe, MheState, Observed, Seen};
pub use mpc::{Decision, Mpc, MpcState, Shooting, Task};
pub use number::{Number, Slope};
pub use panoc::{Objective, Panoc, Progress};
pub use plan::Plan;
pub use problem::{Answer, Optimizer, OptimizerState, Problem};
