//! Extremum seeking on hills whose top is known.
#![cfg(feature = "nalgebra")]

use skeg::{
    Controller, Elapsed,
    seek::{ExtremumSeeker, Wiggle},
};

const DT: f64 = 1e-3;

fn seeker(gain: f64) -> ExtremumSeeker<f64> {
    let wiggle = Wiggle {
        amplitude: 0.2,
        hertz: 10.0,
    };
    ExtremumSeeker::new(wiggle, gain, 0.0, 10.0).starting_at(1.0)
}

/// Runs it for some seconds. The score depends on the output and the time.
fn run(seeker: &mut ExtremumSeeker<f64>, seconds: f64, score: impl Fn(f64, f64) -> f64) {
    let mut u = seeker.best();
    for i in 0..(seconds / DT) as usize {
        let t = i as f64 * DT;
        u = seeker.step(&score(u, t), Elapsed::seconds(DT)).unwrap();
    }
}

#[test]
fn it_climbs_as_fast_as_the_docs_say() {
    let mut seeker = seeker(5.0);
    // A parabola with the curvature 2: the distance shrinks at 5 * 0.2 * 2 / 2 = 1 per second.
    run(&mut seeker, 1.0, |u, _| 25.0 - (u - 5.0).powi(2));
    let expected = 5.0 - 4.0 * (-1.0_f64).exp();
    assert!((seeker.best() - expected).abs() < 0.15, "{}", seeker.best());
    run(&mut seeker, 9.0, |u, _| 25.0 - (u - 5.0).powi(2));
    assert!((seeker.best() - 5.0).abs() < 0.02, "{}", seeker.best());
}

#[test]
fn a_negative_gain_finds_the_bottom() {
    let mut seeker = seeker(-5.0);
    run(&mut seeker, 10.0, |u, _| (u - 7.0).powi(2) - 3.0);
    assert!((seeker.best() - 7.0).abs() < 0.02, "{}", seeker.best());
}

#[test]
fn it_follows_a_top_that_moves() {
    let top = |t: f64| 5.0 + (0.1 * t).sin();
    let mut seeker = seeker(5.0);
    run(&mut seeker, 30.0, |u, t| 25.0 - (u - top(t)).powi(2));
    assert!(
        (seeker.best() - top(30.0)).abs() < 0.15,
        "{}",
        seeker.best()
    );
}

#[test]
fn it_stops_at_its_limits() {
    let mut seeker = seeker(5.0);
    run(&mut seeker, 20.0, |u, _| 3.0 * u);
    // The wiggle pulls it back a tiny bit.
    assert!((9.99..=10.0).contains(&seeker.best()), "{}", seeker.best());
}

#[test]
fn nonsense_is_left_out() {
    let mut seeker = seeker(5.0);
    run(&mut seeker, 1.0, |u, _| -(u - 5.0).powi(2));
    let before = seeker.state();
    assert_eq!(seeker.step(&f64::NAN, Elapsed::seconds(DT)), None);
    assert_eq!(seeker.step(&1.0, Elapsed::seconds(-DT)), None);
    assert_eq!(seeker.state(), before);
}
