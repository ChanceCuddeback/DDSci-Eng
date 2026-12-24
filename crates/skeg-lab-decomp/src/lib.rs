//! Matrix decompositions (Brunton & Kutz, *Data-Driven Science and Engineering*, Ch. 1).
//!
//! * [`svd`]: thin SVD with truncation, low-rank reconstruction and energy.
//! * [`threshold`]: Gavish–Donoho optimal hard threshold for choosing the rank.
//! * [`rsvd`]: randomized SVD with oversampling and power iterations.
//! * [`pca`]: principal component analysis on mean-centered data.

pub mod pca;
pub mod rsvd;
pub mod svd;
pub mod threshold;

pub use pca::Pca;
pub use rsvd::{RsvdOptions, randomized_svd};
pub use svd::Svd;
pub use threshold::{optimal_rank, optimal_threshold};
