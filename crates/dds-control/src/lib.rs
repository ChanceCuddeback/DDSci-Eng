//! Linear control theory (Brunton & Kutz, Ch. 8).
//!
//! * [`StateSpace`]: continuous-time LTI model `ẋ = Ax + Bu`, `y = Cx + Du`;
//!   [`ctrb`], [`obsv`] and rank tests.
//! * [`riccati`]: continuous algebraic Riccati equation, [`lqr`] (optimal
//!   full-state feedback) and [`lqe`] (Kalman filter gain).
//! * [`lyapunov`]: Lyapunov equations and controllability/observability Gramians.
//! * [`place`](mod@place): pole placement for single-input systems (Ackermann).
//! * [`sim`]: zero-order-hold discretization and linear simulation ([`lsim`]).
//!
//! Riccati and Lyapunov equations are solved with the matrix sign function
//! (Roberts 1971; Gardiner & Laub 1986): Newton iteration `Z ← (Z + Z⁻¹)/2` with
//! determinant scaling. It needs only LU factorizations and converges
//! quadratically; MATLAB/SLICOT use Schur-based methods instead, which are more
//! robust for badly conditioned problems.
//!
//! Planned: LQG compensator helper, discrete-time Riccati (DLQR, discrete Kalman),
//! balanced truncation, frequency response (Bode).

pub mod lyapunov;
pub mod place;
pub mod riccati;
mod sign;
pub mod sim;
mod statespace;

pub use lyapunov::{gram_ctrb, gram_obsv, lyap};
pub use place::place;
pub use riccati::{Lqe, Lqr, care, lqe, lqr};
pub use sim::{Discrete, LsimResult, c2d, lsim};
pub use statespace::{StateSpace, ctrb, obsv};
