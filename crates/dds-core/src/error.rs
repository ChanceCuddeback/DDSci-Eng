use thiserror::Error;

/// Error type shared by all `dds` crates.
#[derive(Debug, Error)]
pub enum Error {
    #[error("SVD did not converge")]
    Svd,
    #[error("eigendecomposition did not converge")]
    Eigen,
    #[error("dimension mismatch: {0}")]
    Dimension(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("file format error: {0}")]
    Format(String),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<faer::linalg::solvers::SvdError> for Error {
    fn from(_: faer::linalg::solvers::SvdError) -> Self {
        Error::Svd
    }
}

impl From<faer::linalg::solvers::EvdError> for Error {
    fn from(_: faer::linalg::solvers::EvdError) -> Self {
        Error::Eigen
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
