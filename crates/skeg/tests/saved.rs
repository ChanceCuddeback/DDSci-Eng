//! What is saved has to stay readable, so this spells out the bytes.
#![cfg(all(feature = "nalgebra", feature = "serde"))]

use skeg::{
    Controller,
    kalman::{Estimate, Fused, Kalman, LinearMotion, ScalarSensor, Verdict},
    manifold::Pair,
    nalgebra::{Matrix2, Matrix3, RowVector2, Vector1, Vector2},
};

/// Every number as it is in memory, without anything around it.
fn numbers(numbers: &[f32]) -> Vec<u8> {
    numbers.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn saved(value: &impl serde::Serialize) -> Vec<u8> {
    postcard::to_slice(value, &mut [0; 256]).unwrap().to_vec()
}

#[test]
fn an_estimate_is_its_mean_and_the_columns_of_its_covariance() {
    let estimate = Estimate::new(Vector2::new(1.0_f32, 2.0), Matrix2::new(3.0, 5.0, 4.0, 6.0));
    let bytes = numbers(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(saved(&estimate), bytes);
    assert_eq!(postcard::from_bytes(&bytes), Ok(estimate));

    let verdict = Verdict {
        sensor: 3,
        accepted: true,
        surprise: 0.5,
        lean: -0.25,
        values: 1,
    };
    let fused = Fused { estimate, verdict };
    let bytes = [&bytes, &[3, 1][..], &numbers(&[0.5, -0.25]), &[1]].concat();
    assert_eq!(saved(&fused), bytes);
    assert_eq!(postcard::from_bytes(&bytes), Ok(fused));
}

#[test]
fn a_filter_is_its_estimate_the_root_and_an_offset_for_each_sensor() {
    // The root of it is [[2, 0], [1, 3]].
    let start = Estimate::new(
        Vector2::new(1.0_f32, 2.0),
        Matrix2::new(4.0, 2.0, 2.0, 10.0),
    );
    let sensor = ScalarSensor::new(RowVector2::new(1.0, 0.0), 1.0);
    let filter = Kalman::new(
        LinearMotion::constant_velocity(1.0),
        (sensor, sensor),
        start,
    );
    let root = [2.0, 1.0, 0.0, 3.0];
    let offsets = [0.0; 4];
    let bytes = [saved(&start), numbers(&root), numbers(&offsets)].concat();
    assert_eq!(saved(&filter.state()), bytes);
    assert_eq!(postcard::from_bytes(&bytes), Ok(filter.state()));
}

#[test]
fn a_filter_with_another_state_can_be_saved_as_well() {
    let mean = Pair::<_, 2, _, 1>(Vector2::new(1.0, 2.0), Vector1::new(3.0));
    let estimate = Estimate::<f32, 3, _>::new(mean, Matrix3::identity());
    let bytes = numbers(&[1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(saved(&estimate), bytes);
    assert_eq!(postcard::from_bytes(&bytes), Ok(estimate));
}
