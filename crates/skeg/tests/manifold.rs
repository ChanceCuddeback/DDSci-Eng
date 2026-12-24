//! The laws that filters and controllers rely on, for vectors, angles, rotations and pairs of them.
#![cfg(feature = "nalgebra")]

mod common;
#[path = "common/rotation.rs"]
mod rotation;

use std::f64::consts::{PI, TAU};

use common::Rng;
use rotation::Rotation;
use skeg::{
    manifold::{Manifold, Pair},
    nalgebra::{Matrix3, SMatrix, SVector, Vector1, Vector2, Vector3, Vector6},
    real::{Real, all_finite, real},
};

/// An angle in rad. After a full turn it starts again.
#[derive(Clone, Copy, Debug)]
struct Angle(f64);

impl Manifold<f64, 1> for Angle {
    fn plus(&self, step: &Vector1<f64>) -> Self {
        Self((self.0 + step[0]).rem_euclid(TAU))
    }

    fn minus(&self, from: &Self) -> Vector1<f64> {
        Vector1::new((self.0 - from.0 + PI).rem_euclid(TAU) - PI)
    }
}

/// A random direction of a given length.
fn random<const N: usize>(rng: &mut Rng, length: f64) -> SVector<f64, N> {
    SVector::<f64, N>::from_fn(|_, _| rng.normal()).normalize() * length
}

fn cast<T: Real, const N: usize>(step: &SVector<f64, N>) -> SVector<T, N> {
    step.map(real)
}

/// Checks all laws from `start`, for steps up to `longest`.
fn laws<T, const N: usize, X>(start: X, longest: f64, digits: f64)
where
    T: Real + Into<f64>,
    X: Manifold<T, N>,
{
    let off = |a: SVector<T, N>, b: SVector<T, N>| -> f64 { (a - b).norm().into() };
    let mut rng = Rng(5);
    let mut x = start;
    for i in 0..2000 {
        // Also tiny ones and none at all, where a formula could divide by 0.
        let mut length = || match i % 4 {
            0 => longest,
            1 => longest * 10_f64.powi(-(i % 9)),
            2 => 0.0,
            _ => longest * (0.5 + rng.normal() / 12.0),
        };
        let lengths = [length(), length()];
        let step: SVector<T, N> = cast(&random(&mut rng, lengths[0]));
        let y = x.plus(&cast(&random(&mut rng, lengths[1])));

        assert!(off(x.plus(&SVector::zeros()).minus(&x), SVector::zeros()) < digits);
        assert!(off(x.plus(&step).minus(&x), step) < digits, "{step}");
        let back = x.plus(&y.minus(&x)).minus(&y);
        assert!(off(back, SVector::zeros()) < digits, "{i} {back}");

        x = x.plus(&step);
    }
}

/// Compares the Jacobian with what small changes do. In `f64`, since it takes differences.
fn jacobian<const N: usize, X: Manifold<f64, N>>(x: X, longest: f64) {
    let mut rng = Rng(6);
    for i in 0..500 {
        let length = longest * [1.0, 0.5, 0.1, 0.03, 1e-3, 1e-6, 0.0][i % 7];
        let step = random(&mut rng, length);
        let there = x.plus(&step);
        let small = 1e-5;
        let seen = SMatrix::<f64, N, N>::from_fn(|row, column| {
            let mut change = SVector::zeros();
            change[column] = small;
            let ahead = x.plus(&(step + change)).minus(&there);
            let behind = x.plus(&(step - change)).minus(&there);
            (ahead[row] - behind[row]) / (2.0 * small)
        });
        let claimed = x.plus_jacobian(&step);
        assert!((claimed - seen).norm() < 1e-8, "{step}{claimed}{seen}");
    }
}

#[test]
fn a_vector_keeps_the_laws() {
    laws::<f64, 3, _>(Vector3::new(1.0, 2.0, 3.0), 10.0, 1e-9);
    laws::<f32, 2, _>(Vector2::new(1.0, 2.0), 1.0, 1e-3);
    jacobian(Vector2::new(1.0, 2.0), 10.0);
}

#[test]
fn an_angle_keeps_the_laws() {
    laws::<f64, 1, _>(Angle(6.0), 0.999 * PI, 1e-12);
    jacobian(Angle(6.0), 0.99 * PI);
}

#[test]
fn a_rotation_keeps_the_laws_up_to_half_a_turn() {
    laws::<f64, 3, _>(Rotation::identity(), 0.999 * PI, 1e-12);
    laws::<f32, 3, _>(Rotation::<f32>::identity(), 0.999 * PI, 1e-4);
    jacobian(Rotation::exp(&Vector3::new(1.0, 2.0, 3.0)), 0.99 * PI);
}

#[test]
fn a_pair_keeps_the_laws() {
    let pair = Pair::<_, 3, _, 2>(Rotation::identity(), Vector2::new(1.0, 2.0));
    laws::<f64, 5, _>(pair, 0.999 * PI, 1e-12);
    jacobian::<5, _>(pair, 0.99 * PI);
    // Pairs can be nested.
    let nested = Pair::<_, 1, _, 5>(Angle(3.0), pair);
    laws::<f64, 6, _>(nested, 0.999 * PI, 1e-12);
    jacobian::<6, _>(nested, 0.99 * PI);
}

#[test]
fn a_step_of_a_pair_has_the_first_one_first() {
    let here = Pair::<_, 1, _, 2>(Angle(1.0), Vector2::new(2.0, 3.0));
    let there = Pair::<_, 1, _, 2>(Angle(1.5), Vector2::new(20.0, 30.0));
    let step: Vector3<f64> = there.minus(&here);
    assert!((step - Vector3::new(0.5, 18.0, 27.0)).norm() < 1e-12);
}

/// The example agrees with what is known about rotations: a quarter turn, and matrices.
#[test]
fn the_rotation_is_one() {
    let quarter = Rotation::<f64>::exp(&(Vector3::z() * (PI / 2.0)));
    // Turned to the left, what was to the left is now in front.
    assert!((quarter.seen(&Vector3::y()) - Vector3::x()).norm() < 1e-15);
    let mut rng = Rng(1);
    for _ in 0..100 {
        let step: Vector3<f64> = random(&mut rng, 2.0);
        // The series of the exponential of a matrix.
        let (mut matrix, mut term) = (Matrix3::identity(), Matrix3::identity());
        for k in 1..40 {
            term = term * rotation::cross(&step) / f64::from(k);
            matrix += term;
        }
        let direction = random(&mut rng, 1.0);
        let seen = Rotation::exp(&step).seen(&direction);
        assert!((seen - matrix.transpose() * direction).norm() < 1e-13);
    }
}

#[test]
fn the_step_is_the_short_way() {
    // Three quarters of a turn to the left are one quarter to the right.
    let quarter = Vector3::new(0.0, 0.0, PI / 2.0);
    let start = Rotation::<f64>::exp(&Vector3::new(0.3, -0.2, 0.1));
    let end = start.plus(&quarter).plus(&quarter).plus(&quarter);
    assert!((end.minus(&start) + quarter).norm() < 1e-12);
    assert!((start.minus(&end) - quarter).norm() < 1e-12);

    let step = Angle(0.1).minus(&Angle(0.1).plus(&Vector1::new(1.5 * PI)));
    assert!((step[0] - 0.5 * PI).abs() < 1e-12);
}

#[test]
fn nonsense_shows_in_the_step() {
    let good = Rotation::<f64>::identity();
    for bad in [f64::NAN, f64::INFINITY] {
        let bad = good.plus(&Vector3::new(0.0, bad, 0.0));
        assert!(!all_finite(&bad.minus(&good)));
        assert!(!all_finite(&good.minus(&bad)));
        let pair = Pair::<_, 3, _, 3>(bad, Vector3::zeros());
        let step: Vector6<f64> = pair.minus(&Pair(good, Vector3::zeros()));
        assert!(!all_finite(&step));
    }
}
