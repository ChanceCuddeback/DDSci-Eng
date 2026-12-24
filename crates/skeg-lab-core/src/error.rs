//! The shared error type.

use thiserror::Error;

/// Error type shared by all `skeg-lab` crates.
#[derive(Debug, Error)]
pub enum Error {
    /// faer's SVD did not converge.
    #[error("SVD did not converge")]
    Svd,
    /// faer's eigendecomposition did not converge.
    #[error("eigendecomposition did not converge")]
    Eigen,
    /// An iterative solver (matrix sign function, Lyapunov, …) hit its iteration
    /// limit or a singular step; the message says which and the likely cause.
    #[error("no convergence: {0}")]
    NoConvergence(String),
    /// Matrix or vector shapes are incompatible.
    #[error("dimension mismatch: {0}")]
    Dimension(String),
    /// Arguments have the right shapes but violate a precondition (stability,
    /// controllability, …).
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// A data file could not be parsed or lacks the requested variable.
    #[error("file format error: {0}")]
    Format(String),
    /// Image decoding or encoding failed.
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    /// Underlying I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<faer::linalg::solvers::SvdError> for Error {
    fn from(_: faer::linalg::solvers::SvdError) -> Self {
        Self::Svd
    }
}

impl From<faer::linalg::solvers::EvdError> for Error {
    fn from(_: faer::linalg::solvers::EvdError) -> Self {
        Self::Eigen
    }
}

/// `Result` with [`enum@Error`] as the default error type.
pub type Result<T, E = Error> = std::result::Result<T, E>;
