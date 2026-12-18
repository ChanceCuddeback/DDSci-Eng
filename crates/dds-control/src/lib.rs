//! Linear control theory (Brunton & Kutz, Ch. 8).
//!
//! * [`StateSpace`]: continuous-time LTI model `ẋ = Ax + Bu`, `y = Cx + Du`;
//!   [`ctrb`], [`obsv`] and rank tests.
//! * [`riccati`]: continuous algebraic Riccati equation, [`lqr`] (optimal
//!   full-state feedback) and [`lqe`] (Kalman filter gain).
//! * [`lyapunov`]: Lyapunov equations and controllability/observability Gramians.
//! * [`place`](mod@place): pole placement for single-input systems (Ackermann).
//! * [`sim`]: zero-order-hold discretization and linear simulation ([`lsim`],
//!   [`step`], [`impulse`]).
//! * [`TransferFunction`]: SISO rational transfer functions with arithmetic,
//!   [`feedback`](TransferFunction::feedback), `ss2tf` / `tf2ss` conversions.
//! * [`freq`]: Bode data, gain/phase/stability [`margins`], peak gain and the
//!   [`hinf_norm`] (robust control, Sec. 8.8).
//!
//! Riccati and Lyapunov equations are solved with the matrix sign function
//! (Roberts 1971; Gardiner & Laub 1986): Newton iteration `Z ← (Z + Z⁻¹)/2` with
//! determinant scaling. It needs only LU factorizations and converges
//! quadratically; MATLAB/SLICOT use Schur-based methods instead, which are more
//! robust for badly conditioned problems.
//!
//! Planned: LQG compensator helper, discrete-time Riccati (DLQR, discrete Kalman),
//! balanced truncation, H∞ synthesis.

pub mod freq;
pub mod lyapunov;
pub mod place;
mod poly;
pub mod riccati;
mod sign;
pub mod sim;
mod statespace;
mod tf;

pub use freq::{Bode, Crossing, Margins, SisoResponse, bode, hinf_norm, margins, peak_gain};
pub use lyapunov::{gram_ctrb, gram_obsv, lyap};
pub use place::place;
pub use riccati::{Lqe, Lqr, care, lqe, lqr};
pub use sim::{Discrete, LsimResult, c2d, impulse, lsim, step};
pub use statespace::{StateSpace, ctrb, obsv};
pub use tf::TransferFunction;
