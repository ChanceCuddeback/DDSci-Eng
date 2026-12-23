//! Digital filters against the formula for Butterworth filters.
#![cfg(feature = "nalgebra")]

use std::f64::consts::PI;

use skeg::filter::{Band, Cascade, butterworth};

/// How much of a sine is left after the filter has settled.
fn measured_gain<const S: usize>(mut filter: Cascade<f64, S>, hertz: f64, rate: f64) -> f64 {
    let (mut sin, mut cos) = (0.0, 0.0);
    let settle = 20_000;
    // Whole periods, so that sine and cosine are independent.
    let count = (rate / hertz * 100.0).round() as usize;
    for i in 0..settle + count {
        let angle = 2.0 * PI * hertz * i as f64 / rate;
        let y = filter.step(angle.sin()).unwrap();
        if i >= settle {
            sin += y * angle.sin();
            cos += y * angle.cos();
        }
    }
    2.0 * sin.hypot(cos) / count as f64
}

/// What the formula says. The bilinear transform bends the frequencies like this.
fn butterworth_gain(band: Band, order: i32, hertz: f64, cutoff: f64, rate: f64) -> f64 {
    let ratio = (PI * hertz / rate).tan() / (PI * cutoff / rate).tan();
    let ratio = match band {
        Band::Low => ratio,
        Band::High => 1.0 / ratio,
    };
    1.0 / (1.0 + ratio.powi(2 * order)).sqrt()
}

#[test]
fn it_lets_through_what_the_formula_says() {
    let (cutoff, rate) = (50.0, 1000.0);
    for band in [Band::Low, Band::High] {
        for hertz in [5.0, 25.0, 50.0, 100.0, 200.0] {
            let second = measured_gain(butterworth::<f64, 1>(band, cutoff, rate), hertz, rate);
            let sixth = measured_gain(butterworth::<f64, 3>(band, cutoff, rate), hertz, rate);
            let expected = |order| butterworth_gain(band, order, hertz, cutoff, rate);
            assert!(
                (second - expected(2)).abs() < 1e-6,
                "{band:?} {hertz}: {second}"
            );
            assert!(
                (sixth - expected(6)).abs() < 1e-6,
                "{band:?} {hertz}: {sixth}"
            );
        }
    }
}

#[test]
fn a_settled_filter_does_not_move() {
    let mut low = butterworth::<f64, 2>(Band::Low, 3.0, 1000.0);
    let mut high = butterworth::<f64, 2>(Band::High, 3.0, 1000.0);
    low.settle(21.5);
    high.settle(21.5);
    for _ in 0..1000 {
        assert!((low.step(21.5).unwrap() - 21.5).abs() < 1e-6);
        assert!(high.step(21.5).unwrap().abs() < 1e-6);
    }
}

#[test]
fn nan_is_left_out_and_forgotten() {
    let new = || butterworth::<f32, 2>(Band::Low, 20.0, 1000.0);
    let (mut hit, mut spared) = (new(), new());
    for i in 0..100_u8 {
        assert_eq!(hit.step(f32::NAN), None);
        assert_eq!(hit.step(f32::from(i)), spared.step(f32::from(i)));
    }
}

#[test]
fn single_precision_is_good_enough_down_to_a_thousandth_of_the_rate() {
    let mut rough = butterworth::<f32, 2>(Band::Low, 1.0, 1000.0);
    let mut exact = butterworth::<f64, 2>(Band::Low, 1.0, 1000.0);
    for i in 0..20_000 {
        let x = (f64::from(i) * 0.003).sin() + 5.0;
        let (rough, exact) = (rough.step(x as f32).unwrap(), exact.step(x).unwrap());
        assert!(
            (f64::from(rough) - exact).abs() < 0.05,
            "{i}: {rough} {exact}"
        );
    }
}

#[test]
#[should_panic(expected = "half of the rate")]
fn a_cutoff_that_cannot_be_is_refused() {
    let _ = butterworth::<f32, 1>(Band::Low, 600.0, 1000.0);
}
