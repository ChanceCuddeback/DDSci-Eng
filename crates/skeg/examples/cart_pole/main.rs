//! Swings a pendulum up and balances it, with nothing but two noisy encoders.
//!
//! ```sh
//! cargo run --release -p skeg --example cart_pole
//! ```
//!
//! The library knows nothing about carts. `model.rs` says how this one moves, what it should do and what
//! its sensors see. `Mhe` finds the state from the readings, and `Mpc` plans the force.
//!
//! Each force acts right away here, as if computing took no time. On a chip it does, see `skeg::Anytime`.

mod model;

use core::f64::consts::PI;

use model::{SwingUp, rates};
use skeg::{
    Controller, Elapsed,
    kalman::Estimate,
    nalgebra::{Matrix4, Vector1, Vector2, Vector4},
    optimize::{Mhe, Mpc, Seen},
    sim::rk4,
};

/// The time between two readings, in s.
const STEP: f32 = 0.025;

/// How many steps it plans, and how many readings it goes over again.
const AHEAD: usize = 30;
const BACK: usize = 5;

fn main() {
    let cart = SwingUp {
        step: f64::from(STEP),
        force: 5.0,
        rail: 0.4,
    };
    let mut watcher = Mhe::<f32, _, 4, 1, 2, BACK>::new(cart, hanging()).with_passes(25);
    let mut planner = Mpc::<f32, _, 4, 1, AHEAD, 2>::new(cart, STEP)
        .with_passes(50)
        .with_feedback(Vector4::new(2.0, 0.04, 2.0, 0.01), Vector1::new(0.02));

    // The real one: position, speed, angle from upright and turning rate.
    let mut world = Vector4::new(0.0, 0.0, PI - 0.1, 0.0);
    let mut noise = Noise(1);
    let mut force = Vector1::zeros();
    for i in 0..400_u32 {
        let seen = Seen {
            input: force,
            reading: Some(Vector2::new(
                (world[0] + 1e-3 * noise.next()) as f32,
                (world[2] + 5e-3 * noise.next()) as f32,
            )),
        };
        let time = Elapsed::seconds(if i == 0 { 0.0 } else { STEP });
        let state = watcher.step(&seen, time).expect("a valid reading").state;
        force = planner.step(&state, time).expect("a valid state").input;

        if i.is_multiple_of(10) {
            draw(f64::from(i) * f64::from(STEP), &world, force[0]);
        }
        for _ in 0..25 {
            world = rk4(
                |x| rates::<f64, f64>(x, f64::from(force[0])),
                &world,
                f64::from(STEP) / 25.0,
            );
        }
        assert!(world[0].abs() < 0.45, "it went over the end of the rail");
    }
    assert!(world[2].cos() > 0.999, "it does not stand");
    println!("It stands.");
}

/// What is known at first: it is near the middle, and the pendulum hangs down more or less.
fn hanging() -> Estimate<f32, 4> {
    let spread = Vector4::new(0.05, 0.1, 1.0, 1.0_f32);
    Estimate::new(
        Vector4::new(0.0, 0.0, core::f32::consts::PI, 0.0),
        Matrix4::from_diagonal(&spread.component_mul(&spread)),
    )
}

/// One line: the cart on its rail, and the angle. 0 degrees is upright.
fn draw(seconds: f64, world: &Vector4<f64>, force: f32) {
    let place = ((world[0] + 0.45) / 0.9 * 40.0).round().clamp(0.0, 40.0) as usize;
    let degrees = (world[2].to_degrees() + 180.0).rem_euclid(360.0) - 180.0;
    let rail = format!("{:place$}#", "");
    println!("{seconds:4.2} s |{rail:41}| {degrees:7.1} deg {force:5.1} N");
}

/// Noise that looks random but is the same every time.
struct Noise(u64);

impl Noise {
    /// About normal, with a standard deviation of 1. The sum of twelve uniform numbers.
    fn next(&mut self) -> f64 {
        let mut sum = -6.0;
        for _ in 0..12 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            sum += (self.0 >> 11) as f64 / (1_u64 << 53) as f64;
        }
        sum
    }
}
