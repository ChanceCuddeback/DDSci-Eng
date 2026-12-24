//! A pendulum on a cart, and what it should do. Skeg has no models of its own, so this is what you write.
//!
//! The tests use it too, and the Python script `py/optimize_reference.py` has the same one.

use skeg::{
    nalgebra::{Vector1, Vector2, Vector4},
    optimize::{
        Number, Observed, Task,
        sets::{Range, Set},
    },
    real::Real,
    sim::rk4,
};

/// Swings the pendulum up and balances it, on a rail that ends.
#[derive(Clone, Copy, Debug)]
pub struct SwingUp {
    /// The length of a step in s.
    pub step: f64,
    /// The strongest force in N.
    pub force: f64,
    /// The rail goes from `-rail` to `rail`, in m.
    pub rail: f64,
}

/// How fast position, speed, angle from upright and turning rate change.
pub fn rates<S: Real, T: Number<S>>(x: &Vector4<T>, force: T) -> Vector4<T> {
    let c = |x: f64| -> S { skeg::real::real(x) };
    let (cart, pendulum, length, friction, gravity) = (c(0.5), c(0.1), c(0.3), c(0.1), c(9.81));
    let (sin, cos) = x[2].sin_cos();
    let pull = (x[3] * x[3] * length - cos * gravity) * sin * pendulum;
    let speeding = (force - x[1] * friction + pull) / (sin * sin * pendulum + cart);
    Vector4::new(
        x[1],
        speeding,
        x[3],
        (sin * gravity - speeding * cos) / length,
    )
}

impl<S: Real> Task<S, 4, 1, 2> for SwingUp {
    fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        rk4(
            |x| rates::<S, T>(x, u[0]),
            x,
            skeg::real::real::<S>(self.step),
        )
    }

    fn cost<T: Number<S>>(&self, _: usize, x: &Vector4<T>, u: &Vector1<T>) -> T {
        let c = T::constant;
        // 1 - cos is smooth, and the same after a full turn.
        (T::one() - x[2].cos()) * c(2.0)
            + x[0].squared() * c(1.0)
            + x[1].squared() * c(0.02)
            + x[3].squared() * c(0.005)
            + u[0].squared() * c(0.01)
    }

    fn final_cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
        let c = T::constant;
        (T::one() - x[2].cos()) * c(40.0)
            + x[0].squared() * c(10.0)
            + x[1].squared() * c(2.0)
            + x[3].squared() * c(0.5)
    }

    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(skeg::real::real(self.force))
    }

    fn excess<T: Number<S>>(&self, _: usize, x: &Vector4<T>, _: &Vector1<T>) -> Vector2<T> {
        let rail = T::constant(self.rail);
        Vector2::new(x[0] - rail, -x[0] - rail)
    }
}

/// How it looks from outside: two encoders show where the cart is and how the pendulum hangs. Nothing
/// measures the speeds.
impl<S: Real> Observed<S, 4, 1, 2> for SwingUp {
    fn next<T: Number<S>>(
        &self,
        x: &Vector4<T>,
        force: &Vector1<S>,
        push: &Vector4<T>,
        dt: S,
    ) -> Vector4<T> {
        let c = T::constant;
        // Somebody may bump into the cart, with about 0.3 N.
        let mut next = rk4(|x| rates::<S, T>(x, push[0] * c(0.3) + force[0]), x, dt);
        // And no model is perfect. The turning rate can be off by about 0.1 rad/s after a step.
        next[3] += push[1] * c(0.1);
        next
    }

    fn reading<T: Number<S>>(&self, x: &Vector4<T>) -> Vector2<T> {
        Vector2::new(x[0], x[2])
    }

    fn noise(&self) -> Vector2<S> {
        // In m and rad.
        Vector2::new(skeg::real::real(1e-3), skeg::real::real(5e-3))
    }
}
