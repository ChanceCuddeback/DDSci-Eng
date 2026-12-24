//! Section 8.8, Fig. 8.27: loop transfer function `L`, sensitivity
//! `S = 1/(1 + L)` and complementary sensitivity `T = L/(1 + L)` (Eq. 8.80).
//!
//! The book's example is the pure integrator `L = 1/s`. A second figure raises
//! the gain of `L = k / (s (s + 1)(0.5 s + 1))` to show the trade-off the book
//! describes: more gain pushes `|S|` down at low frequency (better tracking) but
//! the peak `M_S = ‖S‖∞` rises, and `1/M_S` is exactly the distance from the
//! Nyquist curve to `−1` (the stability margin).
//!
//! Run: `cargo run -p ch08-control --bin sensitivity`

use skeg_lab::control::{TransferFunction, bode, margins, peak_gain};
use skeg_lab::core::C64;
use skeg_lab::core::grid::logspace;
use skeg_lab::plot::Figure;

use ch08_control::{bode_panels, figure_path};

fn main() -> anyhow::Result<()> {
    let one = TransferFunction::gain(1.0);
    let s = TransferFunction::s();

    // Fig. 8.27: L = 1/s.
    let l = 1.0 / &s;
    let sens = one.feedback(&l);
    let comp = l.feedback(&one);
    println!("L = 1/s:\nS =\n{sens}\nT =\n{comp}\n");
    let omega = logspace(-2.0, 2.0, 500);
    let (bl, bs, bt) = (bode(&l, &omega), bode(&sens, &omega), bode(&comp, &omega));
    let worst = omega
        .iter()
        .map(|&w| (sens.freq(w) + comp.freq(w) - C64::new(1.0, 0.0)).norm())
        .fold(0.0, f64::max);
    println!("max |S + T − 1| on the grid = {worst:.1e}");
    let (mag, phase) = bode_panels(
        "Loop, sensitivity and complementary sensitivity (Fig. 8.27)",
        &[("L", &bl), ("S", &bs), ("T", &bt)],
    );
    let path = figure_path("fig8_27_sensitivity");
    Figure::new(2, 1)
        .panel_size(800, 380)
        .panel(mag)
        .panel(phase)
        .save(&path)?;
    println!("Wrote {}\n", path.display());

    // Gain sweep on a third-order loop.
    let plant = 1.0 / (&s * (&s + 1.0) * (0.5 * &s + 1.0));
    let omega = logspace(-2.0, 2.0, 2000);
    println!("L = k / (s (s+1)(0.5s+1)):");
    println!("   k    M_S = ‖S‖∞   1/M_S   min|1+L|   GM      PM (deg)");
    let gains = [0.3, 1.0, 2.0];
    let mut curves = Vec::new();
    for k in gains {
        let l = k * &plant;
        let sens = one.feedback(&l);
        let ms = peak_gain(&sens, &omega);
        let m = margins(&l, &omega);
        let gm = m.gain_margin().map_or(f64::INFINITY, |c| c.value);
        let pm = m.phase_margin().map_or(f64::NAN, |c| c.value);
        println!(
            "{k:5.1}   {:9.3}   {:6.3}   {:8.3}   {gm:5.2}   {pm:7.2}",
            ms.value,
            1.0 / ms.value,
            m.stability.value
        );
        curves.push((format!("|S|, k = {k}"), bode(&sens, &omega)));
    }
    let labelled: Vec<(&str, _)> = curves.iter().map(|(n, b)| (n.as_str(), b)).collect();
    let (mag, _) = bode_panels("Sensitivity as the loop gain rises", &labelled);
    let path = figure_path("sensitivity_gain_sweep");
    Figure::new(1, 1)
        .panel_size(800, 450)
        .panel(mag.x_label("Frequency (rad/s)"))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
