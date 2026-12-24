//! What a solver may choose from.
//!
//! A solver needs only one thing from a set: the nearest point in it. That is why any shape works for
//! which you can say that. Write [`Set`] for your own.

use nalgebra::{ComplexField, SVector};
use num_traits::float::FloatCore;

use crate::real::{Real, real};

/// The allowed values of `M` numbers.
///
/// It must be closed and convex: without holes, and without dents. Otherwise there can be two nearest
/// points, and a solver jumps between them.
pub trait Set<S, const M: usize> {
    /// Moves a point to the nearest one that is allowed. One that is allowed stays where it is.
    fn project(&self, point: &mut SVector<S, M>);
}

/// Everything is allowed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Everything;

impl<S, const M: usize> Set<S, M> for Everything {
    fn project(&self, _: &mut SVector<S, M>) {}
}

/// Each number has a lowest and a highest value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range<S, const M: usize> {
    low: SVector<S, M>,
    high: SVector<S, M>,
}

impl<S: Real, const M: usize> Range<S, M> {
    /// Infinity means that there is no limit.
    ///
    /// # Panics
    ///
    /// If a lower limit is above the upper one, or NaN.
    pub fn new(low: SVector<S, M>, high: SVector<S, M>) -> Self {
        assert!(
            low.iter().zip(high.iter()).all(|(low, high)| low <= high),
            "a lower limit must not be above the upper one"
        );
        Self { low, high }
    }

    /// From `-limit` to `limit`, for all of them.
    ///
    /// # Panics
    ///
    /// If `limit` is negative or NaN.
    pub fn within(limit: S) -> Self {
        Self::new(SVector::repeat(-limit), SVector::repeat(limit))
    }
}

impl<S: Real, const M: usize> Set<S, M> for Range<S, M> {
    fn project(&self, point: &mut SVector<S, M>) {
        for ((x, low), high) in point.iter_mut().zip(&self.low).zip(&self.high) {
            *x = FloatCore::max(FloatCore::min(*x, *high), *low);
        }
    }
}

/// Everything that is not further than `radius` from `center`, such as a thrust in any direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ball<S, const M: usize> {
    /// The middle.
    pub center: SVector<S, M>,
    /// How far everything may be from there. Not negative.
    pub radius: S,
}

impl<S: Real, const M: usize> Set<S, M> for Ball<S, M> {
    fn project(&self, point: &mut SVector<S, M>) {
        let away = *point - self.center;
        let square = away.norm_squared();
        if square > self.radius * self.radius {
            *point = self.center + away * (self.radius / ComplexField::sqrt(square));
        }
    }
}

/// Numbers that are not negative and add up to `total`, such as shares of a budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shares<S> {
    /// Above 0.
    pub total: S,
}

impl<S: Real, const M: usize> Set<S, M> for Shares<S> {
    fn project(&self, point: &mut SVector<S, M>) {
        // Lower all numbers alike and cut off at 0. The right amount is between these two. Halving the
        // distance needs no sorting, and as many rounds as a number has digits.
        let average = point.sum() / real::<S>(M as f64);
        let most = self.total / real::<S>(M as f64);
        let mut low = FloatCore::min(point.min(), average) - most;
        let mut high = point.max();
        for _ in 0..60 {
            let middle = (low + high) * real::<S>(0.5);
            let sum = point.map(|x| FloatCore::max(x - middle, S::zero())).sum();
            if sum > self.total {
                low = middle;
            } else {
                high = middle;
            }
        }
        let by = (low + high) * real::<S>(0.5);
        point.apply(|x| *x = FloatCore::max(*x - by, S::zero()));
    }
}
