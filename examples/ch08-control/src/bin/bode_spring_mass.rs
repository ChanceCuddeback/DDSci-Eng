//! Section 8.8, Figs. 8.23–8.25: transfer function, Bode plot, impulse and step
//! responses of the spring-mass-damper `ẍ + ẋ + 2x = u` (Eqs. 8.77–8.78).
//!
//! Also reproduces the book's `ss2tf` / `tf2ss` printout (p. 313) and reports the
//! resonance peak, which for this stable system is its H∞ norm (Eq. 8.82).
//!
//! Run: `cargo run -p ch08-control --bin bode_spring_mass`

use skeg_lab::Mat;
use skeg_lab::control::{StateSpace, TransferFunction, bode, hinf_norm, impulse, peak_gain, step};
use skeg_lab::core::grid::logspace;
use skeg_lab::plot::{Figure, LinePlot, Series};

use ch08_control::{bode_panels, figure_path, fmt_eigs, fmt_mat};

fn main() -> anyhow::Result<()> {
    // Code 8.6: build G from the Laplace variable.
    let s = TransferFunction::s();
    let g = 1.0 / (&s * &s + &s + 2.0);
    println!("G(s) =\n{g}\n");
    println!("poles: {}", fmt_eigs(&g.poles()?));

    // ss2tf on the book's realization, x = [position, velocity].
    let sys = StateSpace::new(
        Mat::from_fn(2, 2, |i, j| [[0.0, 1.0], [-2.0, -1.0]][i][j]),
        Mat::from_fn(2, 1, |i, _| [0.0, 1.0][i]),
        Mat::from_fn(1, 2, |_, j| [1.0, 0.0][j]),
        Mat::zeros(1, 1),
    )?;
    println!(
        "\nss2tf(A, B, C, D) =\n{}\n",
        TransferFunction::from_ss(&sys)?
    );

    // tf2ss gives the controllable canonical form, x = [velocity, position].
    let r = g.to_ss()?;
    println!("tf2ss(G):");
    for (name, m) in [("A", &r.a), ("B", &r.b), ("C", &r.c), ("D", &r.d)] {
        println!("{}", fmt_mat(name, m));
    }

    let omega = logspace(-1.0, 2.0, 600);
    let pk = peak_gain(&g, &omega);
    println!(
        "\nresonance: |G| = {:.4} ({:.2} dB) at ω = {:.4} rad/s (exact: 1/√1.75 at √1.5 = {:.4})",
        pk.value,
        20.0 * pk.value.log10(),
        pk.omega,
        1.5f64.sqrt()
    );
    println!("‖G‖∞ (Hamiltonian two-step method) = {:.6}", hinf_norm(&r)?);

    // Fig. 8.23
    let b = bode(&g, &omega);
    let (mag, phase) = bode_panels("Bode diagram: G(s) = 1/(s² + s + 2)", &[("", &b)]);
    let path = figure_path("fig8_23_bode_spring_mass");
    Figure::new(2, 1)
        .panel_size(800, 380)
        .panel(mag)
        .panel(phase)
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Figs. 8.24 and 8.25 on the book's 0–12 s window.
    let (dt, n) = (0.01, 1201);
    let t: Vec<f64> = (0..n).map(|k| k as f64 * dt).collect();
    let h = impulse(&sys, 0, dt, n)?.output(0);
    let y = step(&sys, 0, dt, n)?.output(0);
    let path = figure_path("fig8_24_25_impulse_step");
    Figure::new(1, 2)
        .panel_size(600, 420)
        .panel(
            LinePlot::new()
                .title("Impulse response (Fig. 8.24)")
                .x_label("Time (s)")
                .y_label("Amplitude")
                .series(Series::line(&t, &h)),
        )
        .panel(
            LinePlot::new()
                .title("Step response (Fig. 8.25)")
                .x_label("Time (s)")
                .y_label("Amplitude")
                .series(Series::line(&t, &y))
                .series(
                    Series::line(&[0.0, 12.0], &[0.5, 0.5])
                        .dashed()
                        .label("G(0) = 1/2"),
                ),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
