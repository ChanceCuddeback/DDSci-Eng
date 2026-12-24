//! A pendulum on a cart, for tests. The Python script `py/optimize_reference.py` has the same one.

use skeg::{
    nalgebra::{Vector1, Vector2, Vector4},
    optimize::{
        Number, Task,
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
