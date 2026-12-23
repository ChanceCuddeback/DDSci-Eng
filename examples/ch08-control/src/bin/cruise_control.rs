//! Section 8.1, Fig. 8.5: open-loop versus closed-loop cruise control
//! (`CH08_SEC01_CruiseControl`).
//!
//! The model says speed equals throttle (`a_model = 1`), but the real car only
//! gives half of that (`a_true = 0.5`), and hills add a disturbance
//! `d = 10 sin(πt)`. Open-loop control trusts the model and is off by half the
//! setpoint plus the full disturbance. Proportional feedback `u = K(w_r − y)`
//! with `K = 50` gives `y = a K/(1 + a K) w_r + d/(1 + a K)`: the steady-state
//! error and the disturbance are both divided by `1 + aK = 26`, the inverse of
//! the static sensitivity.
//!
//! Run: `cargo run -p ch08-control --bin cruise_control`

use std::f64::consts::PI;

use skeg_lab::core::grid::arange;
use skeg_lab::plot::{Figure, LinePlot, Series};

use ch08_control::figure_path;

fn main() -> anyhow::Result<()> {
    let t = arange(0.0, 10.0, 0.01);
    let wr = 60.0;
    let (a_model, a_true) = (1.0, 0.5);
    let k = 50.0;

    let d: Vec<f64> = t.iter().map(|&ti| 10.0 * (PI * ti).sin()).collect();
    let u_ol = wr / a_model;
    let y_ol: Vec<f64> = d.iter().map(|di| a_true * u_ol + di).collect();
    let gain = a_true * k / (1.0 + a_true * k);
    let y_cl: Vec<f64> = d
        .iter()
        .map(|di| gain * wr + di / (1.0 + a_true * k))
        .collect();
    println!(
        "open loop: mean speed {:.1} (target {wr}); closed loop: {:.2}, sensitivity 1/(1 + aK) = {:.4}",
        a_true * u_ol,
        gain * wr,
        1.0 / (1.0 + a_true * k)
    );

    let path = figure_path("fig8_5_cruise_control");
    Figure::new(1, 1)
        .panel_size(800, 450)
        .panel(
            LinePlot::new()
                .title("Open-loop vs. closed-loop cruise control (Fig. 8.5)")
                .x_label("Time")
                .y_label("Speed")
                .y_range(-15.0, 75.0)
                .series(
                    Series::line(&[0.0, 10.0], &[wr, wr])
                        .dashed()
                        .label("Reference"),
                )
                .series(Series::line(&t, &d).label("Disturbance"))
                .series(Series::line(&t, &y_ol).label("Open loop"))
                .series(Series::line(&t, &y_cl).label("Closed loop")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
