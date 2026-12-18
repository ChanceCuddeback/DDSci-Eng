//! Interactive inverted pendulum on a cart (Brunton & Kutz, Section 8.7).
//!
//! * [`design`]: LQR and Kalman filter design from the user's settings.
//! * [`sim`]: real-time nonlinear simulation under open-loop, LQR or LQG control.
//! * [`app`]: the egui front end.

pub mod app;
pub mod design;
pub mod sim;
