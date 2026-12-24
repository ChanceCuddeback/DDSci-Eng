//! Simulated worlds to test against, and straight-line models of them.
//!
//! ```
//! use skeg::{nalgebra::{Vector1, Vector2}, sim};
//!
//! // A pendulum of 1 m: its angle and turning rate, driven by a motor.
//! let pendulum = |x: &Vector2<f64>, u: &Vector1<f64>| Vector2::new(x[1], u[0] - 9.81 * x[0].sin());
//!
//! // Around hanging still, it behaves like this.
//! let (rates, input) = sim::linearize(pendulum, &Vector2::zeros(), &Vector1::zeros());
//! assert!((rates[(1, 0)] + 9.81).abs() < 1e-6);
//! assert!((input[1] - 1.0).abs() < 1e-6);
//!
//! // Let go of it at 0.1 rad. It takes 2 s to swing back and forth.
//! let mut x = Vector2::new(0.1, 0.0);
//! for _ in 0..2006 {
//!     x = sim::rk4(|x| pendulum(x, &Vector1::zeros()), &x, 0.001);
//! }
//! assert!((x[0] - 0.1).abs() < 1e-4);
//! ```

use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use crate::{
    optimize::Number,
    real::{Real, real},
};

/// Moves `state` forward by `dt` seconds, where `rates` says how fast each element changes.
///
/// (This is the classic fourth-order Runge-Kutta method.) Keep `dt` well below the time in which
/// something happens. Half the step makes the error about 16 times smaller.
///
/// `T` is usually the same as `S`. It can also be any other [`Number`], so that a
/// [`Task`](crate::optimize::Task) can use it.
pub fn rk4<S: Real, T: Number<S>, const N: usize>(
    rates: impl Fn(&SVector<T, N>) -> SVector<T, N>,
    state: &SVector<T, N>,
    dt: S,
) -> SVector<T, N> {
    let times = |rates: SVector<T, N>, factor: S| rates.map(|rate| rate * factor);
    let (half, two) = (dt * real::<S>(0.5), real::<S>(2.0));
    let k1 = rates(state);
    let k2 = rates(&(state + times(k1, half)));
    let k3 = rates(&(state + times(k2, half)));
    let k4 = rates(&(state + times(k3, dt)));
    state + times(k1 + times(k2 + k3, two) + k4, dt / real(6.0))
}

/// The matrices `rates` and `input` of `dx/dt = rates * x + input * u`, which describe a system close to
/// a state and a command.
///
/// `system` gives `dx/dt` for a state and a command. Choose a point at which that is 0, such as a
/// pendulum that stands still. `x` and `u` are then the differences to that point.
///
/// It compares the system at points close by, so use `f64`.
pub fn linearize<T: Real, const N: usize, const M: usize>(
    system: impl Fn(&SVector<T, N>, &SVector<T, M>) -> SVector<T, N>,
    state: &SVector<T, N>,
    command: &SVector<T, M>,
) -> (SMatrix<T, N, N>, SMatrix<T, N, M>) {
    // The best compromise between rounding and a straight line that is too long.
    let small = nalgebra::ComplexField::cbrt(<T as FloatCore>::epsilon());
    let step = |x: T| small * FloatCore::max(FloatCore::abs(x), T::one());
    let two = real::<T>(2.0);

    let mut rates = SMatrix::<T, N, N>::zeros();
    let mut input = SMatrix::<T, N, M>::zeros();
    for i in 0..N {
        let h = step(state[i]);
        let mut offset = SVector::<T, N>::zeros();
        offset[i] = h;
        let slope = system(&(state + offset), command) - system(&(state - offset), command);
        rates.set_column(i, &(slope / (two * h)));
    }
    for i in 0..M {
        let h = step(command[i]);
        let mut offset = SVector::<T, M>::zeros();
        offset[i] = h;
        let slope = system(state, &(command + offset)) - system(state, &(command - offset));
        input.set_column(i, &(slope / (two * h)));
    }
    (rates, input)
}
