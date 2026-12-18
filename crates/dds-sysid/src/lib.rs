//! System identification (Brunton & Kutz, Ch. 7 and 9).
//!
//! * [`hankel`]: block-Hankel matrices for delay embedding, HAVOK and ERA.
//! * [`shift_pair`]: split snapshots into `X = [x₀ … x_{m−1}]` and `X' = [x₁ … x_m]`.
//! * [`era`](mod@era): the eigensystem realization algorithm ([`era()`]) and
//!   observer/Kalman filter identification ([`okid`]) (Sec. 9.3).
//!
//! Planned: exact DMD (modes, eigenvalues, amplitudes), DMD with control, `SINDy`
//! (sequentially thresholded least squares + polynomial library), HAVOK.

pub mod era;

pub use era::{Era, era, okid};

use dds_core::{Mat, MatRef};

/// Hankel matrix of a scalar series with `rows` delays:
/// `H[(i, j)] = y[i + j]`, shape `rows × (len − rows + 1)`.
///
/// # Panics
///
/// If `rows` is zero or longer than `y`.
pub fn hankel(y: &[f64], rows: usize) -> Mat {
    assert!(rows >= 1 && rows <= y.len(), "rows must be in 1..=len");
    let cols = y.len() - rows + 1;
    Mat::from_fn(rows, cols, |i, j| y[i + j])
}

/// Split a snapshot matrix (states as columns) into the shifted pair `(X, X')`.
///
/// # Panics
///
/// If there are fewer than two snapshots.
pub fn shift_pair(snapshots: MatRef<'_>) -> (Mat, Mat) {
    let m = snapshots.ncols();
    assert!(m >= 2, "need at least two snapshots");
    let n = snapshots.nrows();
    (
        snapshots.submatrix(0, 0, n, m - 1).to_owned(),
        snapshots.submatrix(0, 1, n, m - 1).to_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(clippy::float_cmp, reason = "small integers are exact in f64")]
    fn hankel_layout() {
        let h = hankel(&[1.0, 2.0, 3.0, 4.0, 5.0], 3);
        assert_eq!((h.nrows(), h.ncols()), (3, 3));
        assert_eq!(h[(0, 0)], 1.0);
        assert_eq!(h[(2, 0)], 3.0);
        assert_eq!(h[(2, 2)], 5.0);
    }

    #[test]
    #[expect(clippy::float_cmp, reason = "small integers are exact in f64")]
    fn shift_pair_offsets_by_one() {
        let s = Mat::from_fn(2, 4, |i, j| (10 * i + j) as f64);
        let (x, xp) = shift_pair(s.as_ref());
        assert_eq!(x.ncols(), 3);
        assert_eq!(x[(1, 1)], 11.0);
        assert_eq!(xp[(1, 1)], 12.0);
    }
}
