//! Extremum seeking through dynamics with a right-half-plane zero (Sec. 10.3,
//! Figs. 10.20–10.22), after the benchmark of Ariyur & Krstić (2003), Sec. 1.3.
//!
//! ```text
//! u ─► F_in(s) = (s − 1)/((s + 2)(s + 1)) ─θ─► J(θ, t) ─► F_out(s) = 1/(s + 1) ─(+noise)─► y
//! ```
//!
//! with `J(θ, t) = 0.05·H(t − 10) + (θ − θ*(t))²`, a step in the objective at
//! `t = 10` and an optimum drifting as `θ*(t) = 0.01 + 0.001 t`. The book's
//! design: high-pass `s/(s + 5)`, compensator `50 (s − 4)/(s − 0.01)` in place of
//! the integrator, perturbation `0.05 sin 5t`, and demodulation lagged by
//! `φ = −∠F_in(5i) = 0.7955` rad.
//!
//! The compensator enters with a minus sign, `−50 (s − 4)/(s − 0.01)`. Like the
//! positive integrator gain of Eq. 10.26, the book's sign climbs to a maximum,
//! and this `J` has a minimum: with the sign as printed the loop runs away and
//! overflows by `t ≈ 55`. The Simulink diagram (Fig. 10.22) must carry the minus
//! in a block the figure does not label.
//!
//! The book writes `0.05 δ(t − 10)` in the formula, but the block in its Simulink
//! model is a step ("Step in J"); this uses the step. The Simulink sensor-noise
//! level is not given; here it is Gaussian with standard deviation 2·10⁻⁴ (a few
//! percent of the perturbation's effect on `J`).
//!
//! Every block is a transfer function discretized by zero-order hold at
//! `dt = 1 ms` and stepped sample by sample.
//!
//! `cargo run -p ch10-data-driven-control --bin esc_rhp_zero`

use anyhow::Result;
use ch10_data_driven_control::figure_path;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use skeg_lab::control::{DiscreteFilter, SisoFilter, TransferFunction, c2d};
use skeg_lab::core::C64;
use skeg_lab::mlc::Esc;
use skeg_lab::plot::{Figure, LinePlot, Series, plotters::style::RGBColor};

const DT: f64 = 1e-3;
const T_FINAL: f64 = 100.0;
const AMPLITUDE: f64 = 0.05;
const OMEGA: f64 = 5.0;
const NOISE: f64 = 2e-4;

fn block(num: &[f64], den: &[f64]) -> Result<DiscreteFilter> {
    let g = TransferFunction::new(num, den)?;
    Ok(DiscreteFilter::new(c2d(&g.to_ss()?, DT))?)
}

fn theta_star(t: f64) -> f64 {
    0.01 + 0.001 * t
}

fn j_star(t: f64) -> f64 {
    if t >= 10.0 { 0.05 } else { 0.0 }
}

fn main() -> Result<()> {
    let f_in_tf = TransferFunction::new(&[1.0, -1.0], &[1.0, 3.0, 2.0])?;
    let phase = -f_in_tf.eval(C64::new(0.0, OMEGA)).arg();
    println!("F_in(s) = {f_in_tf}");
    println!("demodulation phase φ = −∠F_in({OMEGA}i) = {phase:.4} rad (book: 0.7955)");

    let mut f_in = DiscreteFilter::new(c2d(&f_in_tf.to_ss()?, DT))?;
    let mut f_out = block(&[1.0], &[1.0, 1.0])?;
    let hpf = block(&[1.0, 0.0], &[1.0, 5.0])?;
    // −50 (s − 4)/(s − 0.01): negated to seek the minimum (see the module docs).
    let compensator = block(&[-50.0, 200.0], &[1.0, -0.01])?;
    let mut esc = Esc::new(AMPLITUDE, OMEGA, 0.0, hpf, compensator).with_phase(phase);

    let mut rng = StdRng::seed_from_u64(10);
    let noise = Normal::new(0.0, NOISE)?;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "100 000 samples"
    )]
    let steps = (T_FINAL / DT).round() as usize;
    let mut u = 0.0;
    let (mut ts, mut thetas, mut js) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..steps {
        #[expect(
            clippy::cast_precision_loss,
            reason = "sample counts stay far below 2^52"
        )]
        let t = k as f64 * DT;
        let theta = f_in.step(u);
        let j = j_star(t) + (theta - theta_star(t)).powi(2);
        let y = f_out.step(j) + noise.sample(&mut rng);
        u = esc.update(t, y).u;
        ts.push(t);
        thetas.push(theta);
        js.push(j);
    }

    // Tracking quality once the transient is over.
    let from = ts.iter().position(|&t| t >= 30.0).unwrap_or(0);
    let track = thetas[from..]
        .iter()
        .zip(&ts[from..])
        .fold(0.0_f64, |m, (th, &t)| m.max((th - theta_star(t)).abs()));
    let excess = js[from..]
        .iter()
        .zip(&ts[from..])
        .fold(0.0_f64, |m, (j, &t)| m.max(j - j_star(t)));
    println!("for t ≥ 30: max |θ − θ*| = {track:.4}, max J − J* = {excess:.2e}");
    println!(
        "θ(100) = {:.4}, θ*(100) = {:.4}",
        thetas.last().copied().unwrap_or(f64::NAN),
        theta_star(T_FINAL)
    );

    // Plot every 20th sample (5000 points per curve).
    let every = |v: &[f64]| v.iter().step_by(20).copied().collect::<Vec<_>>();
    let t = every(&ts);
    let theta_opt: Vec<f64> = t.iter().map(|&t| theta_star(t)).collect();
    let j_opt: Vec<f64> = t.iter().map(|&t| j_star(t)).collect();
    let black = RGBColor(0, 0, 0);
    let inputs = LinePlot::new()
        .title("Extremum seeking through a right-half-plane zero (Fig. 10.21)")
        .y_label("θ")
        .series(Series::line(&t, &every(&thetas)).width(1).label("θ"))
        .series(
            Series::line(&t, &theta_opt)
                .color(black)
                .dashed()
                .label("θ*"),
        );
    let objective = LinePlot::new()
        .x_label("t")
        .y_label("J")
        .y_range(0.0, 0.1)
        .series(Series::line(&t, &every(&js)).width(1).label("J"))
        .series(Series::line(&t, &j_opt).color(black).dashed().label("J*"));
    let path = figure_path("fig10_21_esc_rhp_zero");
    Figure::new(2, 1)
        .panel_size(900, 330)
        .panel(inputs)
        .panel(objective)
        .save(&path)?;
    println!("wrote {}", path.display());
    Ok(())
}
