//! An orientation in space, as an example of how to implement [`Manifold`].

use num_traits::Float;
use skeg::{
    manifold::Manifold,
    nalgebra::{Matrix3, Quaternion, Vector3},
    real::{Real, real},
};

/// Turns directions as a body sees them into directions in the room. A unit quaternion.
///
/// Steps are angles about the axes of the body, in rad.
#[derive(Clone, Copy, Debug)]
pub struct Rotation<T: Real>(Quaternion<T>);

impl<T: Real + Float> Rotation<T> {
    /// The rotation about the axis `step`, by its length. (The exponential.)
    pub fn exp(step: &Vector3<T>) -> Self {
        let angle = step.norm();
        let half = angle * real(0.5);
        // sin(angle / 2) / angle, which is 0 / 0 for no angle.
        let scale = if angle < real(1e-4) {
            real::<T>(0.5) - angle * angle / real(48.0)
        } else {
            Float::sin(half) / angle
        };
        Self(Quaternion::from_parts(Float::cos(half), step * scale))
    }

    /// The step that leads here from no rotation, by at most half a turn. (The logarithm.)
    pub fn log(&self) -> Vector3<T> {
        // `q` and `-q` are the same rotation. The one with a positive real part is the short way.
        let sign = if self.0.w < T::zero() {
            -T::one()
        } else {
            T::one()
        };
        let (cos, axis) = (self.0.w * sign, self.0.imag() * sign);
        let sin = axis.norm();
        // angle / sin(angle / 2)
        let scale = if sin < real(1e-4) {
            let ratio = sin / cos;
            (real::<T>(2.0) - ratio * ratio * real(2.0 / 3.0)) / cos
        } else {
            Float::atan2(sin, cos) * real(2.0) / sin
        };
        axis * scale
    }

    pub fn inverse(&self) -> Self {
        Self(self.0.conjugate())
    }

    /// First `other`, then this one.
    pub fn after(&self, other: &Self) -> Self {
        // Rounding would let the length drift away from 1.
        Self((self.0 * other.0).normalize())
    }

    /// How the body sees a direction in the room.
    pub fn seen(&self, direction: &Vector3<T>) -> Vector3<T> {
        (self.0.conjugate() * Quaternion::from_imag(*direction) * self.0).imag()
    }
}

/// The matrix for which `cross(a) * b` is the cross product of `a` and `b`.
pub fn cross<T: Real>(a: &Vector3<T>) -> Matrix3<T> {
    a.cross_matrix()
}

/// How `exp(step)` responds to a small change of the step, seen from the body. (The right Jacobian.)
pub fn right_jacobian<T: Real + Float>(step: &Vector3<T>) -> Matrix3<T> {
    let square = step.norm_squared();
    let angle = Float::sqrt(square);
    // (1 - cos(angle)) / angle² and (angle - sin(angle)) / angle³
    let (a, b) = if angle < real(0.1) {
        let series = |terms: [f64; 4]| {
            terms
                .iter()
                .rev()
                .fold(T::zero(), |sum, term| sum * -square + real(1.0 / term))
        };
        (
            series([2.0, 24.0, 720.0, 40_320.0]),
            series([6.0, 120.0, 5_040.0, 362_880.0]),
        )
    } else {
        let half = Float::sin(angle * real(0.5)) / angle;
        (
            half * half * real(2.0),
            (angle - Float::sin(angle)) / (square * angle),
        )
    };
    let cross = cross(step);
    Matrix3::identity() - cross * a + cross * cross * b
}

impl<T: Real + Float> Manifold<T, 3> for Rotation<T> {
    fn plus(&self, step: &Vector3<T>) -> Self {
        self.after(&Self::exp(step))
    }

    fn minus(&self, from: &Self) -> Vector3<T> {
        from.inverse().after(self).log()
    }

    fn transport(&self, step: &Vector3<T>) -> Matrix3<T> {
        // What is fixed in the room turns back, as seen from the body.
        let turned = Self::exp(step);
        Matrix3::from_columns(
            &[Vector3::x(), Vector3::y(), Vector3::z()].map(|axis| turned.seen(&axis)),
        )
    }
}
