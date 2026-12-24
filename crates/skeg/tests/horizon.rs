//! Moving horizon estimation against a Kalman filter from the textbook, and an example from the
//! literature that such a filter gets wrong.
#![cfg(feature = "nalgebra")]

mod common;

use core::task::Poll;

use common::Rng;
use skeg::{
    Anytime, Controller, Elapsed,
    kalman::Estimate,
    nalgebra::{self, Matrix1, Matrix2, SVector, Vector1, Vector2},
    optimize::{Mhe, Number, Observed, Seen, Status},
    real::{Real, real},
    sim::rk4,
};

/// A mass on a spring, pushed by a known force and by chance.
#[derive(Clone, Copy)]
struct Spring;

/// How the state changes from one step to the next: `A x + b u`, and `g` times chance.
fn spring(dt: f64) -> (Matrix2<f64>, Vector2<f64>, Vector2<f64>) {
    let a = Matrix2::new(1.0, dt, -4.0 * dt, 1.0 - 0.3 * dt);
    (
        a,
        Vector2::new(0.0, dt),
        Vector2::new(0.02, 0.2) * dt.sqrt(),
    )
}
const SENSOR: f64 = 0.05;

impl<S: Real> Observed<S, 2, 1, 1> for Spring {
    fn next<T: Number<S>>(
        &self,
        x: &Vector2<T>,
        force: &Vector1<S>,
        push: &Vector2<T>,
        dt: S,
    ) -> Vector2<T> {
        let root: S = nalgebra::ComplexField::sqrt(dt);
        let speeding = x[0] * T::constant(-4.0) - x[1] * T::constant(0.3) + force[0];
        Vector2::new(
            x[0] + x[1] * dt + push[0] * T::constant(0.02) * root,
            x[1] + speeding * dt + push[0] * T::constant(0.2) * root,
        )
    }
    fn reading<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        Vector1::new(x[0])
    }
    fn noise(&self) -> Vector1<S> {
        Vector1::new(real(SENSOR))
    }
}

fn unsure() -> Estimate<f64, 2> {
    Estimate::new(Vector2::new(0.2, -0.1), Matrix2::new(0.5, 0.1, 0.1, 0.8))
}

/// For a linear model, the best explanation of the window and the summary of everything before it is
/// exactly what a Kalman filter says, however long the window is.
#[test]
fn it_is_a_kalman_filter_if_all_is_linear() {
    fn check<const H: usize>() {
        let mut rng = Rng(11);
        let mut ours = Mhe::<f64, _, 2, 1, 1, H>::new(Spring, unsure())
            .with_passes(10_000)
            .with_tolerance(1e-9);
        let Estimate {
            mean: mut x,
            covariance: mut p,
        } = unsure();
        let mut real = Vector2::new(1.0, 0.0);
        for i in 0..60_i32 {
            // Uneven, and some readings are missing.
            let dt = if i == 0 {
                0.0
            } else {
                0.05 + 0.03 * f64::from(i % 3)
            };
            let force = Vector1::new(f64::from(i % 7) - 3.0);
            let (a, b, g) = spring(dt);
            real = a * real + b * force + g * rng.normal();
            let reading = (i % 5 != 4).then(|| Vector1::new(real[0] + SENSOR * rng.normal()));

            let seen = Seen {
                input: force,
                reading,
            };
            let belief = ours.step(&seen, Elapsed::seconds(dt)).unwrap();
            assert_eq!(belief.status, Status::Solved, "{H} {i}: {belief:?}");

            // The textbook.
            if i > 0 {
                x = a * x + b * force;
                p = a * p * a.transpose() + g * g.transpose();
            }
            if let Some(reading) = reading {
                let gain = p.column(0) / (p[(0, 0)] + SENSOR * SENSOR);
                x += gain * (reading[0] - x[0]);
                p -= gain * p.row(0);
            }
            assert!(
                (belief.state - x).norm() < 1e-7,
                "{H} {i}: {} {x}",
                belief.state
            );
            let estimate = ours.estimate();
            assert!((estimate.mean - x).norm() < 1e-7);
            assert!(
                (estimate.covariance - p).norm() < 1e-9,
                "{H} {i}: {estimate:?} {p}"
            );
        }
    }
    check::<2>();
    check::<5>();
    check::<20>();
}

/// Gas A turns into gas B, two for one. A gauge sees only the pressure of both together. (Haseltine and
/// Rawlings, "Critical Evaluation of Extended Kalman Filtering and Moving-Horizon Estimation", 2005.)
#[derive(Clone, Copy)]
struct Reactor;

/// The same, for those who know that there is no negative pressure.
#[derive(Clone, Copy)]
struct Careful;

fn react<S: Real, T: Number<S>>(x: &Vector2<T>, push: &Vector2<T>, dt: S) -> Vector2<T> {
    let rate = |x: &Vector2<T>| {
        let speed = x[0].squared() * T::constant(0.16);
        Vector2::new(speed * T::constant(-2.0), speed)
    };
    rk4(rate, x, dt) + push * T::constant(1e-3)
}

impl<S: Real> Observed<S, 2, 0, 1> for Reactor {
    fn next<T: Number<S>>(
        &self,
        x: &Vector2<T>,
        _: &SVector<S, 0>,
        push: &Vector2<T>,
        dt: S,
    ) -> Vector2<T> {
        react(x, push, dt)
    }
    fn reading<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        Vector1::new(x[0] + x[1])
    }
    fn noise(&self) -> Vector1<S> {
        Vector1::new(real(0.1))
    }
}

impl<S: Real> Observed<S, 2, 0, 1, 2> for Careful {
    fn next<T: Number<S>>(
        &self,
        x: &Vector2<T>,
        _: &SVector<S, 0>,
        push: &Vector2<T>,
        dt: S,
    ) -> Vector2<T> {
        react(x, push, dt)
    }
    fn reading<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        Observed::<S, 2, 0, 1>::reading(&Reactor, x)
    }
    fn noise(&self) -> Vector1<S> {
        Observed::<S, 2, 0, 1>::noise(&Reactor)
    }
    fn excess<T: Number<S>>(&self, x: &Vector2<T>) -> Vector2<T> {
        -x
    }
}

/// The first guess is far off, and says so.
fn guess<S: Real>() -> Estimate<S, 2> {
    Estimate::new(
        Vector2::new(real(0.1), real(4.5)),
        Matrix2::identity() * real::<S>(36.0),
    )
}

/// The readings, and what is really there at the end.
fn reactor() -> (Vec<f64>, Vector2<f64>) {
    let mut rng = Rng(5);
    let mut x = Vector2::new(3.0, 1.0);
    let readings = (0..100)
        .map(|i| {
            if i > 0 {
                let push = Vector2::new(rng.normal(), rng.normal());
                x = react(&x, &push, 0.1);
            }
            x.sum() + 0.1 * rng.normal()
        })
        .collect();
    (readings, x)
}

#[test]
fn it_knows_that_there_is_no_negative_pressure() {
    fn check<S: Real>() {
        let (readings, end) = reactor();
        let mut filter = Mhe::<S, _, 2, 0, 1, 10, 2>::new(Careful, guess());
        let mut state = Vector2::zeros();
        let mut passes = 0;
        for (i, reading) in readings.iter().enumerate() {
            let seen = Seen {
                input: SVector::zeros(),
                reading: Some(Vector1::new(real(*reading))),
            };
            let dt = if i == 0 { 0.0 } else { 0.1 };
            let belief = filter.step(&seen, Elapsed::seconds(real(dt))).unwrap();
            state = belief
                .state
                .map(|x| nalgebra::try_convert::<S, f64>(x).unwrap());
            passes += belief.passes;
            assert!(state.min() > -0.02, "{i}: {belief:?}");
        }
        println!("{state:?} should be {end:?}, {passes} passes");
        assert!((state - end).norm() < 0.15, "{state} {end}");
    }
    check::<f64>();
    check::<f32>();
}

/// That is what the paper says about the extended Kalman filter, and the reason for the test above.
#[test]
fn an_extended_kalman_filter_falls_for_it() {
    let (readings, end) = reactor();
    let Estimate {
        mean: mut x,
        covariance: mut p,
    } = guess::<f64>();
    for (i, reading) in readings.iter().enumerate() {
        if i > 0 {
            let h = 1e-6;
            let column = |d: Vector2<f64>| {
                (react(&(x + d), &Vector2::zeros(), 0.1) - react(&(x - d), &Vector2::zeros(), 0.1))
                    / (2.0 * h)
            };
            let a = Matrix2::from_columns(&[
                column(Vector2::new(h, 0.0)),
                column(Vector2::new(0.0, h)),
            ]);
            x = react(&x, &Vector2::zeros(), 0.1);
            p = a * p * a.transpose() + Matrix2::identity() * 1e-6;
        }
        let c = Matrix1::new(1.0) * nalgebra::RowVector2::new(1.0, 1.0);
        let gain = p * c.transpose() / ((c * p * c.transpose())[0] + 0.01);
        x += gain * (reading - x.sum());
        p -= gain * c * p;
    }
    println!("{x:?} should be {end:?}");
    assert!(
        x[0] < -0.1,
        "it does well here, so this example proves nothing"
    );
}

/// Reading 15 is off by 7 m or so.
#[test]
fn a_wrong_reading_hardly_moves_it() {
    let run = |outliers: Option<f64>| {
        let mut filter = Mhe::<f64, _, 2, 1, 1, 8>::new(Spring, unsure()).with_tolerance(1e-3);
        if let Some(sigmas) = outliers {
            filter = filter.with_outliers(sigmas);
        }
        // It stays where it is without a force.
        let mut worst = 0.0_f64;
        for i in 0..30 {
            let seen = Seen {
                input: Vector1::new(0.0),
                reading: Some(Vector1::new(if i == 15 { 7.0 } else { 0.0 })),
            };
            let dt = if i == 0 { 0.0 } else { 0.1 };
            let belief = filter.step(&seen, Elapsed::seconds(dt)).unwrap();
            if i == 14 {
                // Nothing new, so it is done as soon as it has checked that.
                assert!(belief.passes <= 12, "{belief:?}");
            }
            if i >= 15 {
                worst = worst.max(belief.state[0].abs());
            }
        }
        worst
    };
    let (trusting, careful) = (run(None), run(Some(3.0)));
    println!("{trusting} m, and {careful} m with outliers");
    assert!(trusting > 1.0);
    assert!(careful < 0.1);
}

fn seen(reading: f64) -> Seen<f64, 1, 1> {
    Seen {
        input: Vector1::new(0.5),
        reading: Some(Vector1::new(reading)),
    }
}

#[test]
fn nonsense_changes_nothing() {
    let mut filter = Mhe::<f64, _, 2, 1, 1, 3>::new(Spring, unsure());
    let time = Elapsed::seconds(0.1);
    assert_eq!(filter.estimate(), unsure());
    // Also while the window is full, when it would have to forget something.
    for i in 0..5 {
        let before = filter.state();
        assert_eq!(filter.step(&seen(f64::NAN), time), None);
        let mut broken = seen(0.2);
        broken.input[0] = f64::INFINITY;
        assert_eq!(filter.step(&broken, time), None);
        assert_eq!(filter.step(&seen(0.2), Elapsed::seconds(-1.0)), None);
        // Fine, but it leads to infinity. Only the first reading has nothing before it.
        if i > 0 {
            let forever = Elapsed::seconds(1e200);
            assert_eq!(filter.step(&seen(0.2), forever), None, "{i}");
        }
        assert_eq!(filter.state(), before);
        assert_eq!(filter.advance(), Poll::Ready(None));
        assert!(filter.step(&seen(0.2), time).is_some());
    }
}

/// Other work can go on between the portions, and the answer is the same.
#[test]
fn it_can_work_in_small_portions_and_go_on_later() {
    let new = || Mhe::<f64, _, 2, 1, 1, 4>::new(Spring, unsure());
    let (mut at_once, mut portions) = (new(), new());
    for i in 0..10 {
        let (seen, time) = (seen(0.1 * f64::from(i)), Elapsed::seconds(0.1));
        let expected = at_once.step(&seen, time);
        assert!(portions.begin(&seen, time));
        let belief = loop {
            if let Poll::Ready(belief) = portions.advance() {
                break belief.unwrap();
            }
        };
        assert_eq!(Some(belief), expected);
        // As if it had been saved and read again.
        let mut other = new();
        other.restore(portions.state());
        assert_eq!(other.states().last(), Some(belief.state));
        portions = other;
    }
}

/// Far more readings than fit into the window, in single precision. All that is random is the noise of
/// the sensor, so the uncertainty gets very small.
#[test]
fn it_keeps_going_in_f32() {
    let mut filter = Mhe::<f32, _, 2, 0, 1, 6, 2>::new(Careful, guess());
    let mut x = Vector2::new(3.0, 1.0);
    for i in 0..5000 {
        let seen = Seen {
            input: SVector::zeros(),
            reading: Some(Vector1::new(x.sum() as f32)),
        };
        let time = Elapsed::seconds(if i == 0 { 0.0 } else { 0.1 });
        let belief = filter.step(&seen, time).unwrap();
        assert_ne!(belief.status, Status::Stuck, "{i}: {belief:?}");
        if i > 200 {
            let off = belief.state.map(f64::from) - x;
            assert!(off.norm() < 0.02, "{i}: {} {x}", belief.state);
        }
        x = react(&x, &Vector2::zeros(), 0.1);
    }
}
