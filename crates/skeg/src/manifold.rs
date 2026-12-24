//! States that are not lists of numbers, such as an orientation.
//!
//! Two orientations cannot be added, and their average is not the average of their numbers. But all that
//! a filter or a controller needs is to move a state by a small step, and to find the step between two
//! states. The steps are plain vectors, so uncertainties and gains can stay matrices: they are about steps.
//!
//! [`Manifold`] is that interface. A vector has it already. Implement it for your own type, and
//! [`Kalman`](crate::kalman::Kalman), [`Ukf`](crate::ukf::Ukf) and
//! [`StateFeedback`](crate::feedback::StateFeedback) can work with it.
//!
//! ```
//! use core::f32::consts::{PI, TAU};
//! use skeg::{feedback::StateFeedback, manifold::Manifold};
//! use skeg::nalgebra::{Matrix1, Vector1};
//!
//! /// A direction on a map, in rad. After a full turn it starts again.
//! #[derive(Clone, Copy)]
//! struct Heading(f32);
//!
//! impl Manifold<f32, 1> for Heading {
//!     fn plus(&self, step: &Vector1<f32>) -> Self {
//!         Self((self.0 + step[0]).rem_euclid(TAU))
//!     }
//!     fn minus(&self, from: &Self) -> Vector1<f32> {
//!         // The short way.
//!         Vector1::new((self.0 - from.0 + PI).rem_euclid(TAU) - PI)
//!     }
//! }
//!
//! // From 350° to 10°, it turns by 20° to the left, and not by 340° to the right.
//! let degrees = |angle: f32| Heading(angle.to_radians());
//! let steer = StateFeedback::towards(degrees(10.0), Matrix1::new(1.0));
//! let command = steer.command(&degrees(350.0)).expect("a valid heading");
//! assert!((command[0].to_degrees() - 20.0).abs() < 1e-3);
//! ```
//!
//! # Several things in one state
//!
//! An orientation often comes with a vector, such as how fast it turns or how far off the gyroscope is.
//! [`Pair`] puts two states into one. Nest it for more.
//!
//! # Models
//!
//! Everything small is a step: errors, uncertainties, and what enters a Jacobian. So for a state `x`, a
//! motion or a sensor `f` and a small step `e`, its Jacobian `F` says that
//!
//! - `f(x.plus(e))` is about `f(x).plus(F * e)` for a motion, whose result is a state, and
//! - `f(x.plus(e))` is about `f(x) + H * e` for a sensor, whose result is a vector.
//!
//! What the elements of a step mean is up to the type. For an orientation that turns what a sensor sees into the
//! room, it matters whether a step is about the axes of the sensor or those of the room. Models have to
//! follow the type.
//!
//! # What does not work
//!
//! **Large uncertainties.** An orientation that is uncertain by more than about 1 rad cannot be told from one that is
//! turned the other way. No filter in here can handle that, because they all have only one guess. Start
//! with a rough measurement instead.

use nalgebra::{SMatrix, SVector};

use crate::real::Real;

/// Something that can be moved by a step of `N` numbers. See the [module docs](self).
///
/// These have to hold, up to rounding, for all states `x` and `y` and all steps that are not too long. For
/// orientations, that is less than half a turn.
///
/// - `x.plus(0)` is `x`.
/// - `x.plus(y.minus(x))` is `y`.
/// - `x.plus(step).minus(x)` is `step`.
/// - If there is a NaN or an infinity in one of two states, there is one in the step between them. This is how nonsense gets
///   noticed.
///
/// (Papers write ⊞ and ⊟ for the first two methods, "boxplus" and "boxminus". For a Lie group, they are the
/// product with an exponential, and the logarithm of a quotient. See Solà et al., "A micro Lie theory for
/// state estimation in robotics", 2018.)
#[doc(alias = "boxplus")]
#[doc(alias = "boxminus")]
#[doc(alias = "lie")]
pub trait Manifold<T: Real, const N: usize>: Copy {
    /// Where a step leads to from here.
    #[must_use]
    fn plus(&self, step: &SVector<T, N>) -> Self;

    /// The step that leads from `from` to here. If there are several, the shortest one.
    #[must_use]
    fn minus(&self, from: &Self) -> SVector<T, N>;

    /// How the result of [`plus`](Self::plus) responds to a small change of the step.
    ///
    /// With this matrix `J`, `x.plus(step + change)` is about `x.plus(step).plus(J * change)`. Leave it out if
    /// it makes no difference whether you take two steps after another or their sum, as for vectors
    /// and for turns about one axis. It is the identity then.
    ///
    /// A Kalman filter needs it after a correction, because its uncertainty is about steps from the state, and the state
    /// has just moved. (Error-state filters call that the reset. For rotations that are multiplied from the right,
    /// this is the right Jacobian.)
    #[must_use]
    fn plus_jacobian(&self, _step: &SVector<T, N>) -> SMatrix<T, N, N> {
        SMatrix::identity()
    }
}

impl<T: Real, const N: usize> Manifold<T, N> for SVector<T, N> {
    fn plus(&self, step: &Self) -> Self {
        self + step
    }

    fn minus(&self, from: &Self) -> Self {
        self - from
    }
}

/// Two states as one, such as an orientation and a vector.
///
/// `NA` and `NB` are the sizes of their steps. A step of the pair has the numbers of the first one and then those
/// of the second one.
///
/// ```
/// use skeg::{manifold::{Manifold, Pair}, nalgebra::{Vector1, Vector2, Vector3}};
///
/// // Two vectors, only to show how it works. With an orientation it would be
/// // `Pair<Orientation, 3, Vector3<f32>, 3>`, and a step would have 6 numbers.
/// type Cart = Pair<Vector2<f32>, 2, Vector1<f32>, 1>;
///
/// let start: Cart = Pair(Vector2::new(1.0, 2.0), Vector1::new(3.0));
/// let end = start.plus(&Vector3::new(0.1, 0.2, 0.3));
/// assert_eq!(end.1, Vector1::new(3.3));
/// ```
///
/// It is a [`Manifold`] for `N = NA + NB`. Any other `N` does not compile. (Rust cannot work out the sum by itself yet.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pair<A, const NA: usize, B, const NB: usize>(
    /// The first one.
    pub A,
    /// The second one.
    pub B,
);

impl<T, const N: usize, A, const NA: usize, B, const NB: usize> Manifold<T, N>
    for Pair<A, NA, B, NB>
where
    T: Real,
    A: Manifold<T, NA>,
    B: Manifold<T, NB>,
{
    fn plus(&self, step: &SVector<T, N>) -> Self {
        let (a, b) = split(step);
        Self(self.0.plus(&a), self.1.plus(&b))
    }

    fn minus(&self, from: &Self) -> SVector<T, N> {
        const { assert!(NA + NB == N, "the sizes of a pair must add up") }
        let mut step = SVector::<T, N>::zeros();
        step.fixed_rows_mut::<NA>(0)
            .copy_from(&self.0.minus(&from.0));
        step.fixed_rows_mut::<NB>(NA)
            .copy_from(&self.1.minus(&from.1));
        step
    }

    fn plus_jacobian(&self, step: &SVector<T, N>) -> SMatrix<T, N, N> {
        let (a, b) = split(step);
        let mut jacobian = SMatrix::<T, N, N>::zeros();
        jacobian
            .fixed_view_mut::<NA, NA>(0, 0)
            .copy_from(&self.0.plus_jacobian(&a));
        jacobian
            .fixed_view_mut::<NB, NB>(NA, NA)
            .copy_from(&self.1.plus_jacobian(&b));
        jacobian
    }
}

/// The part of a step for each of a pair.
fn split<T: Real, const N: usize, const NA: usize, const NB: usize>(
    step: &SVector<T, N>,
) -> (SVector<T, NA>, SVector<T, NB>) {
    const { assert!(NA + NB == N, "the sizes of a pair must add up") }
    (
        step.fixed_rows::<NA>(0).into_owned(),
        step.fixed_rows::<NB>(NA).into_owned(),
    )
}
