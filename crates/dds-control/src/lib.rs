//! Linear control theory (Brunton & Kutz, Ch. 8).
//!
//! * [`StateSpace`]: continuous-time LTI model `ẋ = Ax + Bu`, `y = Cx + Du`;
//!   [`ctrb`], [`obsv`] and rank tests.
//! * [`riccati`]: continuous algebraic Riccati equation, [`lqr`] (optimal
//!   full-state feedback) and [`lqe`] (Kalman filter gain).
//! * [`lyapunov`]: Lyapunov equations (continuous [`lyap`], discrete [`dlyap`])
//!   and controllability/observability Gramians.
//! * [`balance`]: balanced realizations, Hankel singular values, balanced
//!   truncation ([`StateSpace::balred`], [`Discrete::balred`]) and balanced POD
//!   ([`bpod`]) (Ch. 9).
//! * [`place`](mod@place): pole placement for single-input systems (Ackermann).
//! * [`sim`]: zero-order-hold discretization, discrete models ([`Discrete`]:
//!   simulation, Markov parameters, Gramians) and linear simulation ([`lsim`],
//!   [`step`], [`impulse`]).
//! * [`TransferFunction`]: SISO rational transfer functions with arithmetic,
//!   [`feedback`](TransferFunction::feedback), `ss2tf` / `tf2ss` conversions.
//! * [`filter`]: sample-by-sample filters: Butterworth [`butter`] / [`Iir`] and
//!   stepped discrete models ([`DiscreteFilter`]) (Ch. 10).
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
//! H∞ synthesis.

pub mod balance;
pub mod filter;
pub mod freq;
pub mod lyapunov;
pub mod place;
mod poly;
pub mod riccati;
mod sign;
pub mod sim;
mod statespace;
mod tf;

pub use balance::{BalancingTransform, Bpod, balancing_transform, bpod, hankel_singular_values};
pub use filter::{Band, DiscreteFilter, Iir, SisoFilter, butter};
pub use freq::{Bode, Crossing, Margins, SisoResponse, bode, hinf_norm, margins, peak_gain};
pub use lyapunov::{dlyap, gram_ctrb, gram_obsv, lyap};
pub use place::place;
pub use riccati::{Lqe, Lqr, care, lqe, lqr};
pub use sim::{Discrete, LsimResult, c2d, impulse, lsim, step};
pub use statespace::{StateSpace, ctrb, obsv};
pub use tf::TransferFunction;
