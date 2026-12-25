//! The unscented filter: equal to the exact answer for straight lines, and honest for curves.
#![cfg(feature = "nalgebra")]

mod common;

use common::Rng;
use skeg::{
    Controller, Elapsed,
    kalman::{Estimate, Kalman, LinearMotion, LinearSensor},
    nalgebra::{Matrix1, Matrix2, RowVector2, SMatrix, SVector, Vector1, Vector2},
    sim::rk4,
    ukf::{NotPositive, Ukf},
};

#[test]
fn for_straight_lines_it_is_a_kalman_filter() {
    let motion = LinearMotion::constant_velocity(0.5);
    let weights = RowVector2::new(1.0, 0.3);
    let noise = Matrix1::new(0.04);
    let start = Estimate::new(Vector2::new(1.0, -1.0), Matrix2::new(2.0, 0.3, 0.3, 1.0));
    let mut exact = Kalman::new(motion, LinearSensor::new(weights, noise), start).with_gate(3.0);
    let mut ukf = Ukf::new(start).with_gate(3.0);

    let dt = 0.1;
    // From the solution of the differential equation.
    let transition = Matrix2::new(1.0, dt, 0.0, 1.0);
    let drift = Matrix2::new(dt * dt * dt / 3.0, dt * dt / 2.0, dt * dt / 2.0, dt) * 0.5;
    let mut rng = Rng(1);
    let mut rejected = 0;
    for i in 0..200 {
        let glitch = if i % 50 == 49 { 30.0 } else { 0.0 };
        let reading = Vector1::new(0.2 * rng.normal() + glitch);
        let fused = exact.step(&reading, Elapsed::seconds(dt)).unwrap();
        ukf.predict(|x| transition * x, &drift).unwrap();
        let verdict = ukf.update(&reading, |x| weights * x, &noise).unwrap();

        assert!((ukf.estimate().mean - fused.estimate.mean).norm() < 1e-9);
        assert!((ukf.estimate().covariance - fused.estimate.covariance).norm() < 1e-9);
        assert!(
            (verdict.surprise - fused.verdict.surprise).abs() < 1e-6 * verdict.surprise.max(1.0)
        );
        assert_eq!(verdict.accepted, fused.verdict.accepted);
        rejected += usize::from(!verdict.accepted);
    }
    assert_eq!(rejected, 4);
}

#[test]
fn it_knows_the_mean_of_a_square() {
    // For x with mean m and variance v, x² has the mean m² + v and the variance 4 m² v + 2 v².
    // An extended Kalman filter would say m² and 4 m² v.
    let (m, v) = (0.5_f64, 0.3);
    let mut ukf = Ukf::new(Estimate::new(Vector1::new(m), Matrix1::new(v)));
    ukf.predict(|x| x.component_mul(x), &Matrix1::zeros())
        .unwrap();
    let Estimate { mean, covariance } = ukf.estimate();
    assert!((mean[0] - (m * m + v)).abs() < 1e-12);
    assert!((covariance[0] - (4.0 * m * m * v + 2.0 * v * v)).abs() < 1e-12);
}

#[test]
fn what_a_curved_sensor_hides_counts_as_noise() {
    // The best straight-line use of a reading x² + noise, for x with mean m and variance v. A filter
    // that ignores the curve would divide by 4 m² v + r, and claim too much.
    let (m, v, r) = (0.5_f64, 0.3, 0.01);
    let mut ukf = Ukf::new(Estimate::new(Vector1::new(m), Matrix1::new(v)));
    let reading = Vector1::new(1.0);
    ukf.update(&reading, |x| x.component_mul(x), &Matrix1::new(r))
        .unwrap();
    let gain = 2.0 * m * v / (4.0 * m * m * v + 2.0 * v * v + r);
    let Estimate { mean, covariance } = ukf.estimate();
    assert!((mean[0] - (m + gain * (1.0 - m * m - v))).abs() < 1e-12);
    assert!((covariance[0] - (v - gain * 2.0 * m * v)).abs() < 1e-12);
}

/// How far off the filter is, compared to what it claims, averaged over time and runs. This is 1 for
/// an honest filter.
fn pendulum(precision_f32: bool) -> f64 {
    let swing = |x: &Vector2<f64>| Vector2::new(x[1], -9.81 * x[0].sin() - 0.1 * x[1]);
    let dt = 0.02;
    let drift = Matrix2::new(1e-6, 0.0, 0.0, 1e-3);
    let sigma: f64 = 0.05;
    let (mut sum, mut count) = (0.0, 0.0);
    for run in 1..=60_u64 {
        let mut rng = Rng(run.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        // Not close to 90°, where the sensor cannot tell one side from the other.
        let start = Vector2::new(1.0, 0.0);
        let mut truth = start + Vector2::new(rng.normal(), rng.normal()) * 0.2;
        let uncertain = Matrix2::identity() * 0.04;
        let mut fine = Ukf::new(Estimate::new(start, uncertain));
        let mut rough = Ukf::new(Estimate::new(start.cast::<f32>(), uncertain.cast()));
        for _ in 0..500 {
            truth = rk4(swing, &truth, dt)
                + Vector2::new(1e-3 * rng.normal(), 1e-3_f64.sqrt() * rng.normal());
            let reading = Vector1::new(truth[0].sin() + sigma * rng.normal());
            let noise = Matrix1::new(sigma * sigma);
            let error = if precision_f32 {
                let swing = |x: &Vector2<f32>| Vector2::new(x[1], -9.81 * x[0].sin() - 0.1 * x[1]);
                rough
                    .predict(|x| rk4(swing, x, dt as f32), &drift.cast())
                    .unwrap();
                rough
                    .update(&reading.cast(), |x| Vector1::new(x[0].sin()), &noise.cast())
                    .unwrap();
                let Estimate { mean, covariance } = rough.estimate();
                let off = truth - mean.cast::<f64>();
                off.dot(&(covariance.cast::<f64>().try_inverse().unwrap() * off))
            } else {
                fine.predict(|x| rk4(swing, x, dt), &drift).unwrap();
                fine.update(&reading, |x| Vector1::new(x[0].sin()), &noise)
                    .unwrap();
                let Estimate { mean, covariance } = fine.estimate();
                let off = truth - mean;
                off.dot(&(covariance.try_inverse().unwrap() * off))
            };
            sum += error / 2.0;
            count += 1.0;
        }
    }
    sum / count
}

#[test]
fn its_uncertainty_is_honest_for_a_pendulum_that_swings_far() {
    for precision_f32 in [false, true] {
        let ratio = pendulum(precision_f32);
        assert!(
            (0.8..1.25).contains(&ratio),
            "f32: {precision_f32}, {ratio}"
        );
    }
}

#[test]
fn angles_can_go_around() {
    // Close to 180°, where readings jump between -180° and 180°.
    let wrap = |a: f64| (a + 180.0).rem_euclid(360.0) - 180.0;
    let mut ukf = Ukf::new(Estimate::new(Vector1::new(178.0), Matrix1::new(25.0)));
    ukf.update_with(
        &Vector1::new(-178.0),
        |x| x.map(wrap),
        |a, b| (a - b).map(wrap),
        &Matrix1::new(25.0),
    )
    .unwrap();
    // Halfway between 178° and 182°.
    assert!((ukf.estimate().mean[0] - 180.0).abs() < 1e-9);
}

#[test]
fn the_covariance_survives_more_than_three_numbers() {
    let start = Estimate::new(SVector::<f32, 7>::zeros(), SMatrix::identity());
    let mut ukf = Ukf::new(start);
    let noise = SMatrix::<f32, 7, 7>::identity() * 1e-3;
    for i in 0..2000_u16 {
        ukf.predict(|x| x.map(|x| x + 0.01 * (3.0 * x).sin()), &noise)
            .unwrap();
        let reading = Vector1::new((f32::from(i) * 0.01).sin());
        ukf.update(
            &reading,
            |x| Vector1::new(x.map(f32::cos).sum()),
            &Matrix1::new(0.1),
        )
        .unwrap();
    }
}

#[test]
fn nonsense_does_no_harm() {
    let start = Estimate::new(Vector1::new(1.0), Matrix1::new(1.0));
    let mut ukf = Ukf::new(start);
    let noise = Matrix1::new(1.0);
    let verdict = ukf.update(&Vector1::new(f64::NAN), |x| *x, &noise).unwrap();
    assert!(!verdict.accepted);
    assert_eq!(ukf.predict(|x| x * f64::NAN, &noise), Err(NotPositive));
    assert_eq!(
        ukf.update(&Vector1::new(1.0), |x| x * f64::INFINITY, &noise),
        Err(NotPositive)
    );
    assert_eq!(*ukf.estimate(), start);

    let certain = Estimate::new(Vector1::new(1.0), Matrix1::new(0.0));
    assert_eq!(Ukf::new(certain).predict(|x| *x, &noise), Err(NotPositive));
}
