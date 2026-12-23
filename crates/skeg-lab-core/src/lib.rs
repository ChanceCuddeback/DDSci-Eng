//! Shared types and utilities for the `skeg-lab` crates.
//!
//! Everything numeric in the `skeg-lab` family is built on [`faer`], re-exported here
//! so downstream crates (and your own projects) use exactly the same version.
//!
//! * [`grid`]: `linspace`, `logspace`, `arange`, `meshgrid`.
//! * [`interp`]: cubic splines (SciPy's `CubicSpline` / `interp1d(kind='cubic')`).
//! * [`image_io`]: grayscale images to and from matrices.
//! * [`imgproc`]: Gaussian blur and anti-aliased resize (`scipy.ndimage` / `skimage`).
//! * [`matlab`]: numeric arrays from MATLAB `.mat` files.
//! * [`linalg`]: small helpers missing from faer (rank, norms, entry-wise max/min,
//!   column/row ops).
//! * [`stats`]: mean, median, histograms and trapezoidal integration with `NumPy`
//!   semantics.

pub mod error;
pub mod grid;
pub mod image_io;
pub mod imgproc;
pub mod interp;
pub mod linalg;
pub mod matlab;
pub mod stats;

pub use error::{Error, Result};
pub use faer;

/// Dense column-major `f64` matrix, the workhorse type across all `skeg-lab` crates.
pub type Mat = faer::Mat<f64>;
/// Borrowed view of a [`Mat`].
pub type MatRef<'a> = faer::MatRef<'a, f64>;
/// Complex `f64` scalar (same type faer uses for complex eigenvalues).
pub type C64 = faer::c64;

/// Commonly used items.
pub mod prelude {
    pub use crate::grid::{arange, linspace, logspace, meshgrid};
    pub use crate::linalg::{frobenius_norm, rank, relative_error};
    pub use crate::{C64, Error, Mat, MatRef, Result};
}
