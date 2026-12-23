//! Extremum-seeking control of an objective with no dynamics (Sec. 10.3,
//! Code 10.4, Figs. 10.18–10.19).
//!
//! The controller perturbs its input with `0.2 sin(2π·10 t)`, high-pass filters
//! the measured objective (1st-order Butterworth at 2 Hz), demodulates and
//! integrates with gain 5. It climbs to the peak of
//!
//! * `J(u) = 25 − (5 − u)²`, a fixed maximum at `u = 5` (Fig. 10.18), and
//! * `J(u, t) = 25 − (5 − u − sin t)²`, a maximum that drifts between 4 and 6
//!   at 1/(2π) Hz, slow next to the 10 Hz perturbation (Fig. 10.19).
//!
//! Sample rates follow the notebooks: 10·2π Hz for the first, 100 Hz for the
//! second.
//!
//! `cargo run -p ch10-data-driven-control --bin esc_static`

use std::f64::consts::TAU;

use anyhow::Result;
use ch10_data_driven_control::figure_path;
use skeg_lab::control::{Band, butter};
use skeg_lab::mlc::{Esc, EscRun, Integrator, esc_static};
use skeg_lab::plot::{Figure, LinePlot, Series, plotters::style::RGBColor};

/// Run the book's controller on `objective` at `freq` Hz for `t_final` s.
fn run(objective: fn(f64, f64) -> f64, freq: f64, t_final: f64) -> Result<EscRun> {
    let dt = 1.0 / freq;
    let mut hpf = butter(1, 2.0 / (freq / 2.0), Band::Highpass)?;
    hpf.settle(objective(0.0, 0.0));
    let mut esc = Esc::new(0.2, TAU * 10.0, 0.0, hpf, Integrator::new(5.0, dt));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "as Python's int(T/dt)"
    )]
    let steps = (t_final / dt) as usize;
    Ok(esc_static(objective, &mut esc, dt, steps))
}

fn plot(run: &EscRun, title: &str, optimum: Option<Vec<f64>>, name: &str) -> Result<()> {
    let mut inputs = LinePlot::new()
        .title(title)
        .y_label("u")
        .series(Series::line(&run.t, &run.u_next).width(1).label("u"))
        .series(Series::line(&run.t, &run.uhat).width(2).label("û"));
    if let Some(opt) = optimum {
        inputs = inputs.series(
            Series::line(&run.t, &opt)
                .color(RGBColor(0, 0, 0))
                .dashed()
                .label("optimal u*"),
        );
    }
    let objective = LinePlot::new()
        .x_label("t")
        .y_label("J")
        .y_range(-1.0, 26.0)
        .series(Series::line(&run.t, &run.j).width(1));
    let path = figure_path(name);
    Figure::new(2, 1)
        .panel_size(900, 330)
        .panel(inputs)
        .panel(objective)
        .save(&path)?;
    println!("  wrote {}", path.display());
    Ok(())
}

/// First time `û` stays within `tol` of `target` for good.
fn settling_time(run: &EscRun, target: f64, tol: f64) -> Option<f64> {
    let last_out = run.uhat.iter().rposition(|u| (u - target).abs() > tol)?;
    run.t.get(last_out + 1).copied()
}

fn main() -> Result<()> {
    println!("Fig. 10.18: J(u) = 25 − (5 − u)², peak at u = 5");
    let fixed = run(|u, _| 25.0 - (5.0 - u).powi(2), TAU * 10.0, 10.0)?;
    let last = fixed.uhat.last().copied().unwrap_or(f64::NAN);
    println!(
        "  {} samples of dt = {:.4} s; final û = {last:.4}",
        fixed.t.len(),
        fixed.t[1]
    );
    if let Some(ts) = settling_time(&fixed, 5.0, 0.05) {
        println!("  û within 0.05 of 5 from t = {ts:.2} s on");
    }
    plot(
        &fixed,
        "Extremum-seeking control, fixed peak (Fig. 10.18)",
        None,
        "fig10_18_esc_fixed",
    )?;

    println!("Fig. 10.19: J(u, t) = 25 − (5 − u − sin t)², peak at u* = 5 − sin t");
    let moving = run(|u, t| 25.0 - (5.0 - u - t.sin()).powi(2), 100.0, 100.0)?;
    let optimum: Vec<f64> = moving.t.iter().map(|t| 5.0 - t.sin()).collect();
    let half = moving.t.len() / 2;
    let track = moving.uhat[half..]
        .iter()
        .zip(&optimum[half..])
        .fold(0.0_f64, |m, (u, o)| m.max((u - o).abs()));
    let j_min = moving.j[half..]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    println!("  over the second half: max |û − u*| = {track:.3}, J ≥ {j_min:.3} (peak 25)");
    plot(
        &moving,
        "Extremum-seeking control, drifting peak (Fig. 10.19)",
        Some(optimum),
        "fig10_19_esc_sinusoidal",
    )?;
    Ok(())
}
