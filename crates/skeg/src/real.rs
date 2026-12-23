//! The numbers that everything here computes with.

use nalgebra::{RealField, SMatrix};
use num_traits::float::FloatCore;

/// A float: `f32` or `f64`.
///
/// Use `f32` for what runs all the time. Most small chips compute `f64` in software, which is many
/// times slower. Use `f64` for [`design`](crate::design), which needs the digits.
pub trait Real: RealField + FloatCore {}

impl<T: RealField + FloatCore> Real for T {}

/// A constant, rounded to `T`.
pub fn real<T: Real>(value: f64) -> T {
    nalgebra::convert(value)
}

/// Removes the asymmetry that rounding causes in a covariance.
pub fn symmetric<T: Real, const N: usize>(m: SMatrix<T, N, N>) -> SMatrix<T, N, N> {
    (m + m.transpose()) * real::<T>(0.5)
}

/// Whether there is no NaN and no infinity in it.
pub(crate) fn all_finite<T: Real, const R: usize, const C: usize>(m: &SMatrix<T, R, C>) -> bool {
    m.iter().all(|x| FloatCore::is_finite(*x))
}
