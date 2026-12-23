//! Data-driven control (Brunton & Kutz, Ch. 10).
//!
//! * [`ga`]: a binary-coded genetic algorithm with elitism, replication,
//!   crossover and mutation (Sec. 10.2, Figs. 10.6–10.7), e.g. to tune PID gains.
//! * [`esc`]: extremum-seeking control, which climbs the gradient of an
//!   objective it can only measure by perturbing its input with a sinusoid
//!   (Sec. 10.3).
//!
//! Planned: DMD with control and `SINDy` with control as models for model
//! predictive control (Sec. 10.1), once DMD and `SINDy` (Ch. 7) are in
//! `skeg-lab-sysid`.

pub mod esc;
pub mod ga;

pub use esc::{Esc, EscRun, EscStep, Integrator, esc_static};
pub use ga::{GaOptions, GaResult, Generation, genetic_algorithm};
