//! Interpolation for parametric reduced-order models (Brunton & Kutz, *Data-Driven
//! Science and Engineering*, 1st ed., Ch. 12).
//!
//! All routines take a basis `Ψ` (`n × r`, modes as columns), typically the leading
//! POD modes, i.e. left singular vectors of a snapshot matrix
//! (`skeg_lab_decomp::Svd::new(x)?.u`).
//!
//! * [`gappy`]: gappy POD (Secs. 12.1–12.2). Fit `r` modal coefficients to point
//!   measurements by least squares on the measured rows, optionally with quadrature
//!   weights, and report the condition number of the gappy matrix `M`.
//! * [`placement`]: greedy measurement selection (Sec. 12.3): add the sensor that
//!   minimizes `κ(M)`, or the cheaper proxy that maximizes the diagonal of `M` minus
//!   its off-diagonal entries.
//! * [`variance`]: maximal-variance candidates (Sec. 12.4): the maximum, minimum and
//!   all local extrema of each mode.
//! * [`mod@deim`]: the discrete empirical interpolation method and its QR-pivoted variant
//!   (Secs. 12.5–12.6), and the oblique interpolation operator `U (PᵀU)⁻¹`. Works for
//!   real and complex bases.

pub mod deim;
pub mod gappy;
pub mod placement;
pub mod variance;

pub use deim::{DeimInterpolant, deim, qdeim, select_rows};
pub use gappy::{GappyFit, gappy_fit, gappy_matrix, indices_to_mask, mask_to_indices};
pub use placement::{Criterion, GreedyPlacement, candidate_scores, greedy_placement};
pub use variance::{ModeExtrema, local_extrema, mode_maxima, mode_minima};

use skeg_lab_core::{Error, Result};

/// Check that every index is below `n`.
pub(crate) fn check_indices(indices: &[usize], n: usize) -> Result<()> {
    match indices.iter().find(|&&i| i >= n) {
        Some(&bad) => Err(Error::Dimension(format!(
            "index {bad} out of range for {n} rows"
        ))),
        None => Ok(()),
    }
}

/// Check that optional weights have one entry per row.
pub(crate) fn check_weights(weights: Option<&[f64]>, n: usize) -> Result<()> {
    match weights {
        Some(w) if w.len() != n => Err(Error::Dimension(format!(
            "{} weights for {n} rows",
            w.len()
        ))),
        _ => Ok(()),
    }
}
