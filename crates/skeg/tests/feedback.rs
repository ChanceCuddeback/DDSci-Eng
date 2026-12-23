//! Control with an estimate, in a simulated world.
#![cfg(feature = "nalgebra")]

mod common;

use common::Rng;
use skeg::{
    Controller, Elapsed, design,
    feedback::{Lqg, StateFeedback},
    kalman::{Actuated, Estimate, Kalman, LinearMotion, ScalarSensor},
    nalgebra::{Matrix1, Matrix2, RowVector2, Vector1, Vector2},
};

const DT: f64 = 0.01;
/// How much the command changes the speed, per second.
const PUSH: f64 = 2.0;
const DENSITY: f64 = 0.01;
const SIGMA: f64 = 0.01;

type Cart = Lqg<f32, 2, 1, ScalarSensor<f32, 2>>;

/// A cart on a rail, whose position is measured.
fn cart(limit: f32) -> Cart {
    let rates = Matrix2::new(0.0, 1.0, 0.0, 0.0);
    let input = Vector2::new(0.0, PUSH);
    let model = design::sample(&rates, &input, DT);
    let gain = design::lqr(
        &model,
        &(Matrix2::new(10.0, 0.0, 0.0, 1.0) * DT),
        &Matrix1::new(0.1 * DT),
    )
    .unwrap();
    let motion = LinearMotion::constant_velocity(DENSITY as f32);
    let filter = Kalman::new(
        Actuated::new(motion, input.cast()),
        ScalarSensor::new(RowVector2::new(1.0, 0.0), SIGMA as f32),
        Estimate::new(Vector2::zeros(), Matrix2::identity()),
    );
    Lqg::new(filter, StateFeedback::new(gain.cast()).with_limit(limit))
}

/// The real cart, moved exactly.
fn moved(state: Vector2<f64>, command: f64, dt: f64) -> Vector2<f64> {
    let a = PUSH * command;
    Vector2::new(
        state[0] + state[1] * dt + a * dt * dt / 2.0,
        state[1] + a * dt,
    )
}

#[test]
fn it_goes_to_the_target_and_stays_there() {
    let mut control = cart(3.0);
    let mut x = Vector2::new(1.0, -0.5);
    let mut rng = Rng(7);
    for i in 0..3000 {
        if i == 1500 {
            control.set_target(Vector2::new(-2.0, 0.0));
        }
        let reading = (x[0] + SIGMA * rng.normal()) as f32;
        let out = control.step(&reading, Elapsed::seconds(DT as f32)).unwrap();
        assert!(out.command[0].abs() <= 3.0);
        x = moved(x, f64::from(out.command[0]), DT);
        x[1] += (DENSITY * DT).sqrt() * rng.normal();
        if i == 1499 {
            assert!(x[0].abs() < 0.05, "{x}");
        }
    }
    assert!((x[0] + 2.0).abs() < 0.05, "{x}");
}

#[test]
fn the_filter_is_not_surprised_by_its_own_commands() {
    // With a limit that it often hits. If the filter believed the command before the limit, or none at
    // all, the readings would surprise it.
    let mut control = cart(0.3);
    let mut x = Vector2::new(2.0, 0.0);
    let mut rng = Rng(3);
    let (mut surprise, mut count, mut limited) = (0.0, 0.0, 0);
    for i in 0..20_000 {
        if i % 1000 == 0 {
            let to = if i % 2000 == 0 { 1.0 } else { -1.0 };
            control.set_target(Vector2::new(to, 0.0));
        }
        let reading = (x[0] + SIGMA * rng.normal()) as f32;
        let out = control.step(&reading, Elapsed::seconds(DT as f32)).unwrap();
        limited += usize::from(out.command[0].abs() >= 0.3);
        if i > 100 {
            surprise += f64::from(out.fused.verdict.surprise);
            count += 1.0;
        }
        x = moved(x, f64::from(out.command[0]), DT);
        // The random push, together with what it does to the position.
        let (a, b) = (rng.normal(), rng.normal());
        let speed = (DENSITY * DT).sqrt() * a;
        x[0] += speed * DT / 2.0 + (DENSITY * DT.powi(3) / 12.0).sqrt() * b;
        x[1] += speed;
    }
    let mean = surprise / count;
    assert!((0.95..1.05).contains(&mean), "{mean}");
    assert!(
        limited > 2000,
        "it proves nothing without the limit: {limited}"
    );
}

#[test]
fn uneven_steps_do_no_harm() {
    let mut control = cart(3.0);
    let mut x = Vector2::new(1.0, 0.0);
    let mut rng = Rng(11);
    let mut dt = 0.0;
    let (mut surprise, mut count) = (0.0, 0.0);
    for _ in 0..5000 {
        let reading = (x[0] + SIGMA * rng.normal()) as f32;
        let out = control.step(&reading, Elapsed::seconds(dt as f32)).unwrap();
        surprise += f64::from(out.fused.verdict.surprise);
        count += 1.0;
        // From 5 to 15 ms.
        dt = DT * (1.0 + 0.5 * (rng.normal() / 3.0).clamp(-1.0, 1.0));
        x = moved(x, f64::from(out.command[0]), dt);
    }
    assert!(x[0].abs() < 0.05, "{x}");
    // There is no random push here, so it is less surprised than it expects.
    assert!(surprise / count < 1.05, "{}", surprise / count);
}

#[test]
fn a_reading_that_makes_no_sense_still_gives_a_command() {
    let mut control = cart(3.0);
    control.step(&1.0, Elapsed::START).unwrap();
    let out = control.step(&f32::NAN, Elapsed::seconds(0.01)).unwrap();
    assert!(!out.fused.verdict.accepted);
    assert!(out.command[0].is_finite() && out.command[0] < 0.0);
}

#[test]
fn a_time_that_makes_no_sense_changes_nothing() {
    let mut control = cart(3.0);
    control.step(&1.0, Elapsed::START).unwrap();
    let before = control.state();
    for dt in [-0.01, f32::NAN, f32::INFINITY] {
        assert!(control.step(&1.0, Elapsed::seconds(dt)).is_none());
        assert_eq!(control.state(), before);
    }
}

#[test]
fn it_goes_on_from_a_saved_state() {
    let mut one = cart(3.0);
    for i in 0..50_u8 {
        one.step(&(f32::from(i) * 0.01), Elapsed::seconds(0.01));
    }
    let mut other = cart(3.0);
    other.restore(one.state());
    for i in 0..50_u8 {
        let (reading, time) = (f32::from(i) * -0.02, Elapsed::seconds(0.01));
        assert_eq!(one.step(&reading, time), other.step(&reading, time));
    }
}

#[test]
fn each_command_is_limited_and_nan_gives_none() {
    let feedback = StateFeedback::new(Matrix2::new(1.0, 0.0, 0.0, -10.0)).with_limit(5.0);
    let command = feedback.command(&Vector2::new(2.0, 3.0));
    assert_eq!(command, Some(Vector2::new(-2.0, 5.0)));
    assert_eq!(feedback.command(&Vector2::new(f64::NAN, 0.0)), None);
    let free = StateFeedback::new(Matrix1::new(1.0)).command(&Vector1::new(-1e30));
    assert_eq!(free, Some(Vector1::new(1e30)));
}
