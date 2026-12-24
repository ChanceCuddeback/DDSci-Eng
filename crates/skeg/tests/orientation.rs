//! Filters and controllers for a state that is not a vector: how something is turned in space.
#![cfg(feature = "nalgebra")]

mod common;
#[path = "common/rotation.rs"]
mod rotation;

use common::Rng;
use num_traits::Float;
use rotation::{Rotation, cross, right_jacobian};
use skeg::{
    Controller, Either, Elapsed, Policy, design,
    feedback::StateFeedback,
    kalman::{Correction, Estimate, Kalman, Motion, Offset, Prediction, SensorModel, Step},
    manifold::{Manifold, Pair},
    nalgebra::{Matrix3, Matrix6, SMatrix, SVector, Vector3},
    optimize::{
        Mpc, Number, Task,
        sets::{Range, Set},
    },
    real::{Real, real},
    ukf::{NotPositive, Ukf},
};

/// How a board is turned, and what its gyroscope reads although it does not turn, in rad/s.
type Board<T> = Pair<Rotation<T>, 3, Vector3<T>, 3>;

/// How good a gyroscope is. These are standard deviations.
#[derive(Clone, Copy)]
struct Grade {
    /// How far off the angle is after 1 s, in rad.
    noise: f64,
    /// How much the offset changes in 1 s, in rad/s.
    drift: f64,
    /// The offset at first, in rad/s.
    offset: f64,
}

const CHEAP: Grade = Grade {
    noise: 0.02,
    drift: 0.005,
    offset: 0.05,
};
const GOOD: Grade = Grade {
    noise: 1e-3,
    drift: 1e-5,
    offset: 1e-3,
};
/// The standard deviation of each number of a direction, whose length is 1.
const DIRECTION: f64 = 0.05;

/// Turns the board by what the gyroscope reads. (`rate` is what it reads now, in rad/s.)
#[derive(Clone, Copy)]
struct Gyro<T> {
    rate: Vector3<T>,
    grade: Grade,
}

/// Puts four small matrices into a large one.
fn blocks<T: Real>(parts: [[Matrix3<T>; 2]; 2]) -> Matrix6<T> {
    Matrix6::from_fn(|i, j| parts[i / 3][j / 3][(i % 3, j % 3)])
}

impl<T: Real + Float> Motion<T, 6, Board<T>> for Gyro<T> {
    fn step(&self, state: &Board<T>, dt: T) -> Step<T, 6, Board<T>> {
        let turn = (self.rate - state.1) * dt;
        let (zero, one) = (Matrix3::zeros(), Matrix3::identity());
        // An error of the angles stays the same in the room, so the axes turn away below it.
        let back = state.0.transport(&turn);
        let spread = right_jacobian(&turn);
        let noise = |sigma: f64| real::<T>(sigma * sigma) * dt;
        Step {
            state: Pair(state.0.plus(&turn), state.1),
            transition: blocks([[back, spread * -dt], [zero, one]]),
            noise: blocks([
                [spread * spread.transpose() * noise(self.grade.noise), zero],
                [zero, one * noise(self.grade.drift)],
            ]),
        }
    }
}

/// Sees a known direction in the room, such as up or north.
struct Direction<T>(Vector3<T>);

impl<T: Real + Float> SensorModel<T, 6, Board<T>> for Direction<T> {
    type Value = Vector3<T>;
    type Shared = Offset<T, 6>;

    fn update(
        &self,
        value: &Vector3<T>,
        prediction: Prediction<'_, T, 6, Board<T>>,
        shared: &mut Offset<T, 6>,
    ) -> Correction<T, 6, Board<T>> {
        let expected = prediction.state().0.seen(&self.0);
        let mut jacobian = SMatrix::<T, 3, 6>::zeros();
        jacobian
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&cross(&expected));
        let noise = Matrix3::identity() * real::<T>(DIRECTION * DIRECTION);
        prediction.correct(value - expected, jacobian, noise, shared)
    }
}

type Filter<T> = Kalman<T, 6, Gyro<T>, (Direction<T>, Direction<T>), Board<T>>;

fn up<T: Real>() -> Vector3<T> {
    Vector3::z()
}

fn north<T: Real>() -> Vector3<T> {
    Vector3::x()
}

fn normal<const N: usize>(rng: &mut Rng, sigma: f64) -> SVector<f64, N> {
    SVector::from_fn(|_, _| sigma * rng.normal())
}

/// How the axes of the room look after a turn of the body.
fn turned_back(turn: &Vector3<f64>) -> Matrix3<f64> {
    let body = Rotation::exp(turn);
    Matrix3::from_columns(&[Vector3::x(), Vector3::y(), Vector3::z()].map(|axis| body.seen(&axis)))
}

/// The real board, and a first guess.
struct World {
    grade: Grade,
    truth: Board<f64>,
    rate: Vector3<f64>,
    start: Estimate<f64, 6, Board<f64>>,
    rng: Rng,
}

impl World {
    /// `sigma` says how far off the first guess is, for each angle in rad.
    fn new(seed: u64, grade: Grade, sigma: f64) -> Self {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let guess = Pair(Rotation::exp(&normal(&mut rng, 1.0)), normal(&mut rng, 0.1));
        let sigmas = SVector::<f64, 6>::from_fn(|i, _| if i < 3 { sigma } else { grade.offset });
        let truth = guess.plus(&normal::<6>(&mut rng, 1.0).component_mul(&sigmas));
        let covariance = SMatrix::from_diagonal(&sigmas.component_mul(&sigmas));
        Self {
            grade,
            truth,
            rate: normal(&mut rng, 1.5),
            start: Estimate::new(guess, covariance),
            rng,
        }
    }

    /// What a filter knows of a gyroscope that reads this.
    fn gyro<T: Real>(&self, read: &Vector3<f64>) -> Gyro<T> {
        Gyro {
            rate: read.map(real),
            grade: self.grade,
        }
    }

    /// Turns for some seconds, and says what the gyroscope read.
    fn turn(&mut self, dt: f64) -> Vector3<f64> {
        let noise: Vector3<f64> = normal(&mut self.rng, self.grade.noise / dt.sqrt());
        let read = self.rate + self.truth.1 + noise;
        self.truth.0 = self.truth.0.plus(&(self.rate * dt));
        self.truth.1 += normal::<3>(&mut self.rng, self.grade.drift * dt.sqrt());
        read
    }

    /// What a sensor sees of a direction.
    fn see(&mut self, direction: &Vector3<f64>) -> Vector3<f64> {
        self.truth.0.seen(direction) + normal::<3>(&mut self.rng, DIRECTION)
    }

    /// Squared error relative to the claimed covariance. Averages 6 if the claim is right.
    fn error(&self, mean: &Board<f64>, covariance: &Matrix6<f64>) -> f64 {
        let off: SVector<f64, 6> = self.truth.minus(mean);
        off.dot(&(covariance.try_inverse().unwrap() * off))
    }
}

/// The filters with other numbers, to run the same test with `f32`.
fn cast<T: Real + Float>(from: &Estimate<f64, 6, Board<f64>>) -> Estimate<T, 6, Board<T>> {
    let mean = Pair(
        Rotation::exp(&from.mean.0.log().map(real)),
        from.mean.1.map(real),
    );
    Estimate::new(mean, from.covariance.map(real))
}

fn wide<T: Real + Float + Into<f64>>(
    from: &Estimate<T, 6, Board<T>>,
) -> Estimate<f64, 6, Board<f64>> {
    let mean = Pair(
        Rotation::exp(&from.mean.0.log().map(Into::into)),
        from.mean.1.map(Into::into),
    );
    Estimate::new(mean, from.covariance.map(Into::into))
}

/// What a Kalman filter and an unscented one say after `count` readings of what is up. If `with_north`,
/// every second one is of what is north instead.
fn both<T: Real + Float + Into<f64>>(
    world: &mut World,
    count: i32,
    with_north: bool,
) -> [Estimate<f64, 6, Board<f64>>; 2] {
    let start = cast::<T>(&world.start);
    let still = world.gyro(&Vector3::zeros());
    let mut kalman: Filter<T> = Kalman::new(still, (Direction(up()), Direction(north())), start);
    let mut ukf = Ukf::new(start);
    let noise = Matrix3::identity() * real::<T>(DIRECTION * DIRECTION);
    for i in 0..count {
        let dt = 0.02 + 0.01 * f64::from(i % 3);
        let read = world.turn(dt);
        let gyro = world.gyro(&read);
        let is_north = with_north && i % 2 == 1;
        let direction = if is_north { north() } else { up() };
        let seen = world.see(&direction).map(real);
        let dt = real::<T>(dt);

        *kalman.motion_mut() = gyro;
        let value = if is_north {
            Either::Second(seen)
        } else {
            Either::First(seen)
        };
        kalman.step(&value, Elapsed::seconds(dt)).unwrap();

        let step = gyro.step(&ukf.estimate().mean, dt);
        ukf.predict(|x| gyro.step(x, dt).state, &step.noise)
            .unwrap();
        let direction = direction.map(real::<T>);
        ukf.update(&seen, |x| x.0.seen(&direction), &noise).unwrap();
    }
    [wide(kalman.estimate()), wide(ukf.estimate())]
}

/// Whether the average of `runs` chi-squared numbers with `N` degrees of freedom is within four sigmas.
fn is_honest(average: f64, freedom: f64, runs: u64) -> bool {
    (average - freedom).abs() < 4.0 * (2.0 * freedom / runs as f64).sqrt()
}

#[test]
fn the_claimed_uncertainty_is_the_real_one() {
    fn check<T: Real + Float + Into<f64>>() {
        let runs = 2_000;
        let mut sums = [0.0; 2];
        for seed in 1..=runs {
            let mut world = World::new(seed, CHEAP, 0.2);
            for (sum, estimate) in sums.iter_mut().zip(both::<T>(&mut world, 60, true)) {
                *sum += world.error(&estimate.mean, &estimate.covariance);
            }
        }
        for sum in sums {
            assert!(is_honest(sum / runs as f64, 6.0, runs), "{sums:?}");
        }
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn both_filters_agree_if_little_is_unknown() {
    for seed in 1..=50 {
        let mut world = World::new(seed, CHEAP, 0.01);
        let [kalman, ukf] = both::<f64>(&mut world, 60, true);
        let off: SVector<f64, 6> = ukf.mean.minus(&kalman.mean);
        for i in 0..6 {
            // In standard deviations.
            assert!(off[i].abs() < 0.02 * kalman.sigma(i), "{off}");
            let ratio = ukf.sigma(i) / kalman.sigma(i);
            assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
        }
    }
}

/// Without a sensor for north, nobody knows the heading. After hundreds of readings, a filter must still
/// say so, or it ignores the first one that does know it.
///
/// This fails if the covariance is moved to the new mean with the right Jacobian, which looks like the
/// exact answer. The unseen direction then mixes with the others, and the claimed error of the heading
/// shrinks to half.
#[test]
fn a_filter_does_not_become_sure_of_what_no_sensor_sees() {
    let runs = 200;
    // The error, and those of the heading in rad: the real one and the claimed one.
    let mut sums = [[0.0; 3]; 2];
    for seed in 1..=runs {
        let mut world = World::new(seed, GOOD, 0.3);
        for (sum, estimate) in sums.iter_mut().zip(both::<f64>(&mut world, 500, false)) {
            let Estimate { mean, covariance } = estimate;
            let vertical = mean.0.seen(&up());
            let angles = covariance.fixed_view::<3, 3>(0, 0);
            sum[0] += world.error(&mean, &covariance);
            sum[1] += world.truth.0.minus(&mean.0).dot(&vertical).powi(2);
            sum[2] += vertical.dot(&(angles * vertical));
        }
    }
    for [error, real, claimed] in sums {
        assert!(is_honest(error / runs as f64, 6.0, runs), "{sums:?}");
        // For 200 runs, the real one is only known to 5 %.
        let ratio = (claimed / real).sqrt();
        assert!((0.8..1.2).contains(&ratio), "{sums:?}");
        // Nobody could tell since the start.
        assert!((claimed / runs as f64).sqrt() > 0.29, "{sums:?}");
    }
}

/// A star camera sees how the whole board is turned. It knows two angles very well and the third one badly.
/// Its axes are those of the board, and so are those of the errors that a filter claims after it.
#[test]
fn a_large_correction_turns_the_uncertainty_along() {
    let runs = 4_000;
    let sigmas = Vector3::new(0.02, 0.02, 0.1);
    let mut rng = Rng(9);
    let mut sums = [0.0; 2];
    for _ in 0..runs {
        let guess = Rotation::<f64>::exp(&normal(&mut rng, 1.0));
        let truth = guess.plus(&normal(&mut rng, 0.6));
        let reading = truth.plus(&normal::<3>(&mut rng, 1.0).component_mul(&sigmas));
        let start = Estimate::new(guess, Matrix3::identity() * 0.36);

        // The noise is about steps from the reading. As the docs of `Ukf` say, this is how to see it from
        // the guess.
        let residual = reading.minus(&guess);
        let looks = reading.transport(&guess.minus(&reading)) * Matrix3::from_diagonal(&sigmas);
        let correction = Prediction::on_time(&start).correct(
            residual,
            Matrix3::identity(),
            looks * looks.transpose(),
            &mut Offset::default(),
        );
        let kalman = correction.fused().estimate;

        let mut ukf = Ukf::new(start);
        let noise = looks * looks.transpose();
        ukf.update(&residual, |x| x.minus(&guess), &noise).unwrap();

        for (sum, estimate) in sums.iter_mut().zip([kalman, *ukf.estimate()]) {
            let off = truth.minus(&estimate.mean);
            *sum += off.dot(&(estimate.covariance.try_inverse().unwrap() * off));
        }
    }
    for sum in sums {
        assert!(is_honest(sum / runs as f64, 3.0, runs), "{sums:?}");
    }
}

/// A correction is the same as for a vector of angles that starts at 0. Only then, the new state becomes
/// the place from which the angles count.
#[test]
fn a_correction_is_that_of_the_step_and_then_a_new_start() {
    let mut rng = Rng(4);
    for _ in 0..100 {
        let random = |rng: &mut Rng, size: f64| {
            let root = Matrix3::from_fn(|_, _| size * rng.normal());
            root * root.transpose() + Matrix3::identity() * 0.01
        };
        let (covariance, noise) = (random(&mut rng, 0.5), random(&mut rng, 0.3));
        let jacobian = Matrix3::from_fn(|_, _| rng.normal());
        let residual = normal::<3>(&mut rng, 1.0);

        let guess = Rotation::<f64>::exp(&normal(&mut rng, 1.0));
        let turned = *Prediction::on_time(&Estimate::new(guess, covariance))
            .correct(residual, jacobian, noise, &mut Offset::default())
            .fused();
        // From a textbook.
        let shared = covariance * jacobian.transpose();
        let gain = shared * (jacobian * shared + noise).try_inverse().unwrap();
        let step = gain * residual;
        let after = covariance - gain * shared.transpose();

        assert!(turned.estimate.mean.minus(&guess.plus(&step)).norm() < 1e-12);
        let moved = turned_back(&step);
        let expected = moved * after * moved.transpose();
        assert!((turned.estimate.covariance - expected).norm() < 1e-11);
    }
}

/// The error of an angle stays the same in the room. So if the board turns, it is about other axes of the
/// board.
#[test]
fn the_uncertainty_is_about_the_axes_of_the_new_state() {
    let turn = Vector3::new(0.3, -1.2, 1.5);
    let covariance = Matrix3::new(0.04, 0.01, 0.0, 0.01, 0.09, 0.0, 0.0, 0.0, 0.01);
    let start = Estimate::new(Rotation::exp(&Vector3::new(1.0, 2.0, 0.5)), covariance);
    let mut ukf = Ukf::new(start);
    ukf.predict(|x| x.plus(&turn), &Matrix3::zeros()).unwrap();

    let back = turned_back(&turn);
    let expected = back * covariance * back.transpose();
    assert!((ukf.estimate().covariance - expected).norm() < 1e-14);
    assert!(ukf.estimate().mean.minus(&start.mean.plus(&turn)).norm() < 1e-14);
}

/// The sensor for "up" sees what was a bit earlier or later, always by the same time.
#[test]
fn a_timing_offset_is_accounted_for() {
    let runs = 2_000;
    let most = 0.03;
    let average = |stated: f64| {
        let mut sum = 0.0;
        for seed in 1..=runs {
            let mut world = World::new(seed, CHEAP, 0.2);
            let start = world.start;
            let still = world.gyro(&Vector3::zeros());
            let mut filter: Filter<f64> =
                Kalman::new(still, (Direction(up()), Direction(north())), start);
            let late = most * (2.0 * (world.rng.normal() * 1e3).rem_euclid(1.0) - 1.0);
            for i in 0..100 {
                let dt = 0.02;
                filter.motion_mut().rate = world.turn(dt);
                let mut time = Elapsed::seconds(dt);
                let value = if i % 2 == 0 {
                    time.give_or_take = stated;
                    let then = world.truth.0.plus(&(world.rate * late));
                    Either::First(then.seen(&up()) + normal::<3>(&mut world.rng, DIRECTION))
                } else {
                    Either::Second(world.see(&north()))
                };
                filter.step(&value, time).unwrap();
            }
            let Estimate { mean, covariance } = filter.estimate();
            sum += world.error(mean, covariance);
        }
        sum / runs as f64
    };
    let (honest, silent) = (average(most), average(0.0));
    assert!(is_honest(honest, 6.0, runs), "{honest}");
    assert!(silent > 9.0, "{silent}");
}

#[test]
fn a_part_of_the_state_can_be_kept() {
    let mut world = World::new(3, CHEAP, 0.3);
    let mut start = world.start;
    // Errors of the angles and of the offset are related, so a reading would change both.
    start.covariance[(0, 3)] = 0.01;
    start.covariance[(3, 0)] = 0.01;
    let seen = world.see(&up());
    let update = |prediction| Direction(up()).update(&seen, prediction, &mut Offset::default());
    let all = update(Prediction::on_time(&start)).fused().estimate;
    let some = update(Prediction::on_time(&start).only(3)).fused().estimate;
    assert!((all.mean.1 - start.mean.1).norm() > 1e-3);
    assert_eq!(some.mean.1, start.mean.1);
    let offset =
        |estimate: &Estimate<f64, 6, _>| estimate.covariance.fixed_view::<3, 3>(3, 3).into_owned();
    assert!((offset(&some) - offset(&start)).norm() < 1e-15);
    assert!(some.mean.0.minus(&all.mean.0).norm() < 1e-12);
}

#[test]
fn nonsense_does_no_harm() {
    let mut world = World::new(1, CHEAP, 0.1);
    let still = world.gyro(&Vector3::zeros());
    let mut filter: Filter<f64> =
        Kalman::new(still, (Direction(up()), Direction(north())), world.start);
    let bad = Vector3::new(0.0, f64::NAN, 1.0);
    let fused = filter
        .step(&Either::First(bad), Elapsed::seconds(0.0))
        .unwrap();
    assert!(!fused.verdict.accepted);
    let off: SVector<f64, 6> = fused.estimate.mean.minus(&world.start.mean);
    assert!(off.norm() < 1e-15);

    let mut ukf = Ukf::new(world.start);
    let noise = Matrix6::identity() * 1e-6;
    let broken = |x: &Board<f64>| Pair(x.0.plus(&bad), x.1);
    assert_eq!(ukf.predict(broken, &noise), Err(NotPositive));
    let good = world.see(&up());
    let verdict = ukf.update(&good, |x| x.0.seen(&up()), &(Matrix3::identity() * 0.01));
    assert!(verdict.unwrap().accepted);
}

/// A satellite. Its state is how it is turned and how fast it turns, and the command is a torque about each
/// of its axes in Nm.
type Satellite = Pair<Rotation<f32>, 3, Vector3<f32>, 3>;

#[test]
fn a_satellite_takes_the_short_way() {
    // In kg m².
    let inertia = Vector3::new(1.0, 2.0, 1.5);
    let dt = 0.02;
    // Close to the target, an angle changes with the rate, and the rate with the torque.
    let (zero, one) = (Matrix3::zeros(), Matrix3::identity());
    let rates = blocks([[zero, one], [zero, zero]]);
    let mut input = SMatrix::<f64, 6, 3>::zeros();
    for i in 0..3 {
        input[(i + 3, i)] = 1.0 / inertia[i];
    }
    let model = design::sample(&rates, &input, dt);
    let gain = design::lqr(&model, &(Matrix6::identity() * dt), &(one * dt)).unwrap();

    let fly = |target: Rotation<f32>, start: Rotation<f32>| {
        let target: Satellite = Pair(target, Vector3::zeros());
        let control = StateFeedback::towards(target, gain.cast::<f32>()).with_limit(1.0);
        let mut state: Satellite = Pair(start, Vector3::zeros());
        let mut turned = 0.0;
        let (inertia, dt) = (inertia.cast::<f32>(), dt as f32);
        for _ in 0..1500 {
            let torque = Policy::command(&control, &state, 0.0).unwrap();
            assert!(torque.amax() <= 1.0);
            let spin = state.1.component_mul(&inertia);
            state.1 += (torque - state.1.cross(&spin)).component_div(&inertia) * dt;
            state.0 = state.0.plus(&(state.1 * dt));
            turned += state.1.norm() * dt;
        }
        let off: SVector<f32, 6> = target.minus(&state);
        assert!(off.norm() < 1e-3, "{off}");
        turned
    };
    let mut rng = Rng(2);
    for _ in 0..50 {
        let start = Rotation::exp(&normal::<3>(&mut rng, 1.0).cast());
        // 200° to the left, which are 160° to the right.
        let axis = normal::<3>(&mut rng, 1.0).normalize().cast();
        let third = axis * 200_f32.to_radians() / 3.0;
        let target = start.plus(&third).plus(&third).plus(&third);
        let turned = fly(target, start).to_degrees();
        assert!((159.0..180.0).contains(&turned), "{turned}");
    }
}

/// Turns something whose inertia is 1 kg m² about all axes, with torques of up to 1 Nm.
///
/// The planner only knows vectors, so its state is the step from the target to where it is, and the rate.
struct Turn;

const STEP: f64 = 0.1;

impl<S: Real> Task<S, 6, 3> for Turn {
    fn next<T: Number<S>>(&self, state: &SVector<T, 6>, torque: &Vector3<T>) -> SVector<T, 6> {
        let part = |i: usize| Vector3::new(state[i], state[i + 1], state[i + 2]);
        let (step, rate) = (part(0), part(3) + torque * T::constant(STEP / 2.0));
        let cross = |a: &Vector3<T>, b: &Vector3<T>| {
            Vector3::new(
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            )
        };
        // How fast the step changes. It is a series that ends after the second term.
        let once = cross(&step, &rate);
        let twice = cross(&step, &once);
        let change = rate + once * T::constant(0.5) + twice * T::constant(1.0 / 12.0);
        let step = step + change * T::constant(STEP);
        let rate = part(3) + torque * T::constant(STEP);
        SVector::from_fn(|i, _| if i < 3 { step[i] } else { rate[i - 3] })
    }

    fn cost<T: Number<S>>(&self, _: usize, state: &SVector<T, 6>, torque: &Vector3<T>) -> T {
        let sum = |numbers: &[T]| numbers.iter().fold(T::zero(), |sum, x| sum + x.squared());
        sum(state.as_slice()) + sum(torque.as_slice()) * T::constant(0.1)
    }

    fn final_cost<T: Number<S>>(&self, state: &SVector<T, 6>) -> T {
        self.cost(0, state, &Vector3::zeros()) * T::constant(10.0)
    }

    fn allowed(&self) -> impl Set<S, 3> {
        Range::within(S::one())
    }
}

#[test]
fn a_planner_can_use_steps_from_a_fixed_rotation() {
    let mut rng = Rng(8);
    for _ in 0..5 {
        let target = Rotation::<f32>::exp(&normal::<3>(&mut rng, 1.0).cast());
        let axis = normal::<3>(&mut rng, 1.0).normalize().cast();
        let mut turned = target.plus(&(axis * 120_f32.to_radians()));
        let mut rate = normal::<3>(&mut rng, 0.2).cast::<f32>();
        // What the model says about a step without a torque is what really happens.
        let free = |step: Vector3<f32>| {
            let state = SVector::from_fn(|i, _| if i < 3 { step[i] } else { rate[i - 3] });
            let next: SVector<f32, 6> = Turn.next(&state, &Vector3::zeros());
            next.fixed_rows::<3>(0).into_owned()
        };
        let next = turned.plus(&(rate * STEP as f32)).minus(&target);
        assert!((free(turned.minus(&target)) - next).norm() < 3e-3);

        let mut control = Mpc::<f32, Turn, 6, 3, 25>::new(Turn, STEP as f32);
        let mut time = Elapsed::START;
        for _ in 0..80 {
            let step = turned.minus(&target);
            let state =
                SVector::<f32, 6>::from_fn(|i, _| if i < 3 { step[i] } else { rate[i - 3] });
            let torque = control.step(&state, time).unwrap().input;
            time = Elapsed::seconds(STEP as f32);
            for _ in 0..10 {
                let dt = STEP as f32 / 10.0;
                turned = turned.plus(&((rate + torque * (dt / 2.0)) * dt));
                rate += torque * dt;
            }
        }
        let off = turned.minus(&target).norm() + rate.norm();
        assert!(off < 0.01, "{off}");
    }
}
