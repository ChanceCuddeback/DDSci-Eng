//! Estimates the state of something that does not follow straight lines.
//!
//! [`Kalman`](crate::kalman::Kalman) needs to know how its models respond to small changes, which you
//! would have to work out by hand for anything nonlinear. A [`Ukf`] needs only the models themselves.
//! It tries them at a few points around the estimate and sees where they end up. (This is known as an
//! unscented Kalman filter.) It also copes better with strong curves, for about twice the work.
//!
//! It still has only one guess. If two states explain a reading equally well, such as a pendulum that
//! leans to either side of straight up, it can settle on the wrong one and be sure of it.
//!
//! ```
//! use skeg::{kalman::Estimate, nalgebra::{Matrix1, Matrix2, Vector1, Vector2}, sim::rk4, ukf::Ukf};
//!
//! // A pendulum of 1 m, seen by a sensor that measures how far to the side it is.
//! let swing = |x: &Vector2<f32>| Vector2::new(x[1], -9.81 * x[0].sin());
//! let sensor = |x: &Vector2<f32>| Vector1::new(x[0].sin());
//!
//! let mut filter = Ukf::new(Estimate::new(Vector2::new(0.5, 0.0), Matrix2::identity() * 0.1));
//! filter.predict(|x| rk4(swing, x, 0.01), &(Matrix2::identity() * 1e-4))?;
//! let verdict = filter.update(&Vector1::new(0.47), sensor, &Matrix1::new(1e-4))?;
//! assert!(verdict.accepted);
//! # Ok::<(), skeg::ukf::NotPositive>(())
//! ```
//!
//! The state can also be something else than a vector, such as an orientation. See
//! [`manifold`](crate::manifold). The covariance is then about steps from the estimate. The filter tries
//! points up to `sqrt(N)` standard deviations away, at least `sqrt(3)`, and for an orientation, these have
//! to be less than half a turn.

use nalgebra::{SMatrix, SVector};

use crate::{
    kalman::{Estimate, Offset, Prediction, RootEstimate, Verdict},
    manifold::Manifold,
    real::{Real, all_finite, real, symmetric},
    root,
};

/// The covariance is not one, so there are no points around the estimate.
///
/// Either it was not valid from the start, or a model gave NaN, or the noise figures are far too small
/// for the precision of the numbers. Start a new filter.
#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[error("the covariance is not positive definite")]
pub struct NotPositive;

/// An unscented Kalman filter for a state of `N` numbers. See the [module docs](self).
///
/// `X` is the type of the state, which is a vector unless you say something else.
///
/// If there is an error, the estimate stays as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ukf<T, const N: usize, X = SVector<T, N>> {
    estimate: Estimate<T, N, X>,
    /// The same with its root, once there was a step.
    known: Option<RootEstimate<T, N, X>>,
    gate: Option<T>,
}

impl<T: Real, const N: usize, X: Manifold<T, N>> Ukf<T, N, X> {
    /// `start` is what you know at first. Its uncertainty must not be 0 in any direction.
    pub const fn new(start: Estimate<T, N, X>) -> Self {
        Self {
            estimate: start,
            known: None,
            gate: None,
        }
    }

    /// Ignores readings that are too far off to be noise. See
    /// [`Kalman::with_gate`](crate::kalman::Kalman::with_gate).
    #[must_use]
    pub const fn with_gate(mut self, sigmas: T) -> Self {
        self.gate = Some(sigmas);
        self
    }

    /// What is known at present.
    pub const fn estimate(&self) -> &Estimate<T, N, X> {
        &self.estimate
    }

    /// Moves on in time. `motion` gives the new state for an old one, and `noise` is the covariance of
    /// the randomness that entered meanwhile. It is about steps from the new state.
    ///
    /// # Errors
    ///
    /// If the covariance is not valid, or `motion` gives NaN or infinity.
    pub fn predict(
        &mut self,
        motion: impl Fn(&X) -> X,
        noise: &SMatrix<T, N, N>,
    ) -> Result<(), NotPositive> {
        let points = self.points()?;
        let (center, mut seen) = Seen::new(&points, motion, X::minus);
        let mean = seen.settle(&center);
        let root = seen.root(noise);
        // The step from a state to itself is 0, unless there is nonsense in it.
        if !(all_finite(&mean.minus(&mean)) && all_finite(&root)) {
            return Err(NotPositive);
        }
        self.set(RootEstimate::from_root(mean, root));
        Ok(())
    }

    /// Uses a reading of `M` numbers. `sensor` gives the reading that a state should lead to, and `noise`
    /// is the covariance of one reading.
    ///
    /// # Errors
    ///
    /// If the covariance is not valid, or `sensor` gives NaN or infinity. A reading that is NaN is no
    /// error. It is not [accepted](Verdict::accepted).
    pub fn update<const M: usize>(
        &mut self,
        reading: &SVector<T, M>,
        sensor: impl Fn(&X) -> SVector<T, M>,
        noise: &SMatrix<T, M, M>,
    ) -> Result<Verdict<T>, NotPositive> {
        self.update_with(reading, sensor, |a, b| a - b, noise)
    }

    /// Like [`update`](Self::update), for readings that cannot simply be subtracted.
    ///
    /// `difference` gives the first reading minus the second one. For an angle, that has to be the
    /// short way round: 10° from 5° to 355°, and not 350°.
    ///
    /// For a sensor that measures a whole orientation, use [`update`](Self::update) with
    /// [steps](Manifold::minus) from a copy of the present mean instead:
    /// `ukf.update(&reading.minus(&mean), |x| x.minus(&mean), &noise)`.
    ///
    /// The noise is then about steps from the mean. If yours is about steps from the reading, use
    /// `m * noise * m.transpose()`, where `m` is `reading.transport(&mean.minus(&reading))`.
    ///
    /// # Errors
    ///
    /// The same as for [`update`](Self::update).
    pub fn update_with<const M: usize>(
        &mut self,
        reading: &SVector<T, M>,
        sensor: impl Fn(&X) -> SVector<T, M>,
        difference: impl Fn(&SVector<T, M>, &SVector<T, M>) -> SVector<T, M>,
        noise: &SMatrix<T, M, M>,
    ) -> Result<Verdict<T>, NotPositive> {
        let points = self.points()?;
        let (center, seen) = Seen::new(&points, sensor, &difference);
        let mean = center + seen.shift;
        // The straight line that fits the points best. What it misses counts as noise.
        let slope = points
            .root
            .solve_lower_triangular(&seen.together().transpose())
            .and_then(|half| points.root.tr_solve_lower_triangular(&half))
            .ok_or(NotPositive)?
            .transpose();
        let straight = slope * points.root;
        let curve = symmetric(seen.covariance() - straight * straight.transpose());
        if !(all_finite(&mean) && all_finite(&curve) && all_finite(&slope)) {
            return Err(NotPositive);
        }
        let residual = difference(reading, &mean);
        let known = self.known();
        let prediction = Prediction::from_root(&known).with_gate(self.gate);
        let correction = prediction.correct(residual, slope, noise + curve, &mut Offset::default());
        self.set(correction.known());
        Ok(correction.fused().verdict)
    }

    fn known(&self) -> RootEstimate<T, N, X> {
        self.known
            .unwrap_or_else(|| RootEstimate::new(self.estimate))
    }

    const fn set(&mut self, known: RootEstimate<T, N, X>) {
        self.estimate = *known.estimate();
        self.known = Some(known);
    }

    /// Points around the estimate that have its mean and its covariance.
    fn points(&self) -> Result<Points<T, N, X>, NotPositive> {
        let root = *self.known().root();
        // Nothing can be 0 or NaN there.
        if !root.diagonal().iter().all(|pivot| *pivot > T::zero()) {
            return Err(NotPositive);
        }
        // For up to three numbers, this also gets the fourth moment of a Gaussian right. For more, the
        // weight in the middle would be negative, which can ruin the covariance.
        let n = real::<T>(N as f64);
        let extra = real::<T>(3_usize.saturating_sub(N) as f64);
        let spread = n + extra;
        Ok(Points {
            mean: self.estimate.mean,
            root,
            reach: nalgebra::ComplexField::sqrt(spread),
            middle: extra / spread,
            outside: T::one() / (spread * real(2.0)),
        })
    }
}

/// How often to look for the mean again if states are not vectors.
const ROUNDS: usize = 3;

/// The points at which a model is tried.
struct Points<T, const N: usize, X> {
    mean: X,
    /// Its columns are the directions, one standard deviation long.
    root: SMatrix<T, N, N>,
    /// How many standard deviations away the points are.
    reach: T,
    /// The weight of the point in the middle, and of each of the others.
    middle: T,
    outside: T,
}

/// What a model makes of the points.
struct Seen<'a, T, const N: usize, const M: usize, X> {
    points: &'a Points<T, N, X>,
    /// How far the mean is from what became of the point in the middle.
    shift: SVector<T, M>,
    /// How far each result is from the mean: the middle, and both sides of each direction.
    middle: SVector<T, M>,
    sides: [[SVector<T, M>; 2]; N],
}

impl<'a, T, const N: usize, const M: usize, X> Seen<'a, T, N, M, X>
where
    T: Real,
    X: Manifold<T, N>,
{
    /// Also gives what became of the point in the middle.
    fn new<Y>(
        points: &'a Points<T, N, X>,
        model: impl Fn(&X) -> Y,
        difference: impl Fn(&Y, &Y) -> SVector<T, M>,
    ) -> (Y, Self) {
        let center = model(&points.mean);
        let sides: [[_; 2]; N] = core::array::from_fn(|i| {
            let away = points.root.column(i) * points.reach;
            [away, -away].map(|away| difference(&model(&points.mean.plus(&away)), &center))
        });
        let mut shift = SVector::<T, M>::zeros();
        for side in sides.iter().flatten() {
            shift += side * points.outside;
        }
        let seen = Self {
            points,
            shift,
            middle: -shift,
            sides: sides.map(|pair| pair.map(|side| side - shift)),
        };
        (center, seen)
    }

    fn covariance(&self) -> SMatrix<T, M, M> {
        let mut sum = self.middle * self.middle.transpose() * self.points.middle;
        for side in self.sides.iter().flatten() {
            sum += side * side.transpose() * self.points.outside;
        }
        sum
    }

    /// How the results change together with the state.
    fn together(&self) -> SMatrix<T, M, N> {
        let mut sum = SMatrix::zeros();
        for (i, [plus, minus]) in self.sides.iter().enumerate() {
            let away = self.points.root.column(i) * self.points.reach;
            sum += (plus - minus) * away.transpose() * self.points.outside;
        }
        sum
    }
}

impl<T: Real, const N: usize, X: Manifold<T, N>> Seen<'_, T, N, N, X> {
    /// The root of the covariance, together with some `noise`.
    fn root(&self, noise: &SMatrix<T, N, N>) -> SMatrix<T, N, N> {
        let sqrt = nalgebra::ComplexField::sqrt;
        let weight = sqrt(self.points.outside);
        let side = |k: usize| SMatrix::<T, N, N>::from_fn(|row, i| self.sides[i][k][row] * weight);
        let root = root::sum(root::root(noise), side(0));
        let root = root::sum(root, side(1));
        root::sum(root, self.middle * sqrt(self.points.middle))
    }

    /// The mean, for a model whose results are states. From now on, all steps start there.
    fn settle(&mut self, center: &X) -> X {
        let mut mean = center.plus(&self.shift);
        if X::FLAT {
            return mean;
        }
        // The average of steps from one state is only close to the mean. Seen from there, it is much
        // closer. What is left is below a thousandth of a standard deviation, even if that is 0.5 rad.
        let results = self
            .sides
            .map(|pair| pair.map(|side| center.plus(&(side + self.shift))));
        for round in 0..=ROUNDS {
            if round > 0 {
                let mut shift = self.middle * self.points.middle;
                for side in self.sides.iter().flatten() {
                    shift += side * self.points.outside;
                }
                mean = mean.plus(&shift);
            }
            self.middle = center.minus(&mean);
            self.sides = results.map(|pair| pair.map(|result| result.minus(&mean)));
        }
        mean
    }
}
