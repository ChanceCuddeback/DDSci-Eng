//! Section 8.7 (notebook `CH08_SEC07_2b)`: which single sensor best observes the
//! pendulum-down system once the cart position `x` is dropped from the state?
//!
//! `x` never appears in the dynamics, so it is only observable if measured
//! directly. For the reduced state `(v, θ, ω)`, compare the determinant of the
//! observability Gramian, a measure of how much signal energy each sensor
//! collects from the state (larger is better).
//!
//! Run: `cargo run -p ch08-control --bin sensor_selection`

use skeg_lab::Mat;
use skeg_lab::control::{StateSpace, gram_obsv, obsv};
use skeg_lab::core::linalg::{log_abs_det, rank};

use ch08_control::linear_model;

fn main() -> anyhow::Result<()> {
    let (a, b) = linear_model(false);

    println!("Full state, measuring one variable at a time:");
    for (j, name) in ["x", "v", "θ", "ω"].iter().enumerate() {
        let c = Mat::from_fn(1, 4, |_, k| if k == j { 1.0 } else { 0.0 });
        println!(
            "  measure {name}: rank(obsv) = {}",
            rank(obsv(a.as_ref(), c.as_ref()).as_ref(), None)?
        );
    }

    // Reduced system without the cart position (rows/cols 1..4).
    let ah = a.as_ref().submatrix(1, 1, 3, 3).to_owned();
    let bh = b.as_ref().submatrix(1, 0, 3, 1).to_owned();
    println!("\nReduced state (v, θ, ω):");
    for (j, name) in ["v", "θ", "ω"].iter().enumerate() {
        let ch = Mat::from_fn(1, 3, |_, k| if k == j { 1.0 } else { 0.0 });
        let sys = StateSpace::new(ah.clone(), bh.clone(), ch, Mat::zeros(1, 1))?;
        let wo = gram_obsv(&sys)?;
        println!(
            "  measure {name}: det(W_o) = {:.4e}",
            log_abs_det(wo.as_ref()).exp()
        );
    }
    Ok(())
}
