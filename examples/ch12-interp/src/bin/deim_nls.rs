//! Section 12.6, DEIM for the nonlinear Schrödinger equation (Codes 12.10–12.19,
//! Fig. 12.16).
//!
//! `i u_t + ½ u_xx + |u|² u = 0` with `u(x, 0) = 2 sech x` (the `N = 2` breather) on
//! 256 points of `[−20, 20)`, 61 snapshots on `t ∈ [0, 2π]`. A rank-3 POD basis `Ψ`
//! of the snapshots, a rank-3 basis `Ξ` of the nonlinear snapshots `i|u|²u`, three
//! DEIM points, and the Galerkin ROM
//!
//! ```text
//! ȧ = Ψᴴ L Ψ a + i Ψᴴ Ξ (PᵀΞ)⁻¹ |PᵀΨ a|² (PᵀΨ a),   L = (i/2) ∂ₓₓ
//! ```
//!
//! which evaluates the cubic term at three grid points only.
//!
//! * `fig12_16_deim_rom.png`: (a) `|u|` of the full simulation, (b) `|Ψ a|` of the ROM,
//!   (c) `−Re Ψ` on `x ∈ [−4, 4]` with the DEIM points, (d) the same with the
//!   Q-DEIM points of Code 12.19.
//!
//! Time stepping: the full model uses an integrating-factor RK4 in Fourier space and
//! the ROM classical RK4, both with 100 steps per output interval; the notebook uses
//! `odeint` and the book's MATLAB `ode45` (described in the text as "4th-order
//! Runge–Kutta"; it is the adaptive Dormand–Prince 4(5) pair).
//!
//! The notebook projects with `Psi.T` (plain transpose) where MATLAB's `Psi'` is the
//! conjugate transpose. For complex POD modes that is a different, non-orthogonal
//! projection (`Ψᵀ Ψ ≠ I`); it does little harm in the notebook only because LAPACK
//! happens to return modes that are nearly real here (imaginary parts below 0.007).
//! This example uses `Ψᴴ` as the book does; faer's SVD fixes the phases of the modes
//! differently, but `Ψ a(t)` does not depend on them. The ROM tracks
//! `|u|` to about 3% but drifts in phase, so the error in `u` itself grows to tens of
//! percent by `t = 2π` (printed below). Code 12.19 pivots the QR of the full
//! nonlinear snapshot matrix `NL.'`; pivoting `Ξ_rᵀ` (the usual Q-DEIM) is also shown.
//! For this example all three give the same points (x = 0, −0.3125, −0.625), as the
//! book says.

use ch12_interp::{NlsSetup, deim_rom, figure_path, modulus, waterfall};
use skeg_lab::Mat;
use skeg_lab::core::C64;
use skeg_lab::interp::qdeim;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Series};

fn main() -> anyhow::Result<()> {
    let setup = NlsSetup::book();
    let r = 3;
    let rom = deim_rom(&setup, r, 100)?;
    let x = &setup.x;
    let t = &setup.t;
    println!(
        "DEIM points: {:?} at x = {:?}",
        rom.deim,
        rom.deim.iter().map(|&i| x[i]).collect::<Vec<_>>()
    );

    // Code 12.19: Q-DEIM from the nonlinear snapshots, and from the basis Ξ_r.
    let nl = skeg_lab::faer::Mat::<C64>::from_fn(rom.x_full.nrows(), rom.x_full.ncols(), |i, j| {
        let u = rom.x_full[(i, j)];
        C64::new(0.0, 1.0) * u.norm_sqr() * u
    });
    let q_nl = qdeim(nl.as_ref(), r)?;
    let q_xi = qdeim(rom.xi.as_ref(), r)?;
    println!("Q-DEIM points: qr(NL.') {q_nl:?}, qr(Ξ_r') {q_xi:?}");

    let rel = |a: skeg_lab::faer::MatRef<'_, C64>| {
        (a - rom.x_full.as_ref()).norm_l2() / rom.x_full.norm_l2()
    };
    let abs_full = modulus(rom.x_full.as_ref());
    let abs_rom = modulus(rom.x_rom.as_ref());
    println!(
        "ROM relative error: u {:.3e}, |u| {:.3e}",
        rel(rom.x_rom.as_ref()),
        (&abs_rom - &abs_full).norm_l2() / abs_full.norm_l2()
    );

    // Fig. 12.16 (a), (b): waterfalls of |u|.
    let full_fig = waterfall(x, t, abs_full.as_ref(), 2.0, 0.6)
        .title("(a) full simulation |u(x, t)|")
        .x_range(-20.0, 34.0);
    let rom_fig = waterfall(x, t, abs_rom.as_ref(), 2.0, 0.6)
        .title("(b) rank-3 DEIM ROM |Ψ a(t)|")
        .x_range(-20.0, 34.0);

    // (c), (d): -Re Ψ on [-4, 4] with interpolation points as ±1 spikes.
    let modes_panel = |pts: &[usize], title: &str| {
        let mut p = LinePlot::new()
            .title(title.to_string())
            .x_range(-4.0, 4.0)
            .y_range(-1.0, 1.0)
            .x_label("x");
        for j in 0..r {
            let y: Vec<f64> = (0..x.len()).map(|i| -rom.psi[(i, j)].re).collect();
            p = p.series(Series::line(x, &y).label(format!("−Re ψ{}", j + 1)));
        }
        for &i in pts {
            p = p.series(
                Series::line(&[x[i], x[i]], &[-1.0, 1.0])
                    .color(RGBColor(0, 0, 0))
                    .width(3),
            );
        }
        p
    };
    Figure::new(2, 2)
        .panel_size(650, 500)
        .panel(full_fig)
        .panel(rom_fig)
        .panel(modes_panel(&rom.deim, "(c) POD modes and DEIM points"))
        .panel(modes_panel(
            &q_nl,
            "(d) POD modes and Q-DEIM points, qr(NL.')",
        ))
        .save(figure_path("fig12_16_deim_rom.png"))?;

    // Space-time view of the error, for reference.
    let diff = Mat::from_fn(abs_full.nrows(), abs_full.ncols(), |i, j| {
        abs_rom[(i, j)] - abs_full[(i, j)]
    });
    println!(
        "max | |u_rom| − |u| | = {:.3}",
        skeg_lab::core::linalg::max_abs(diff.as_ref())
    );
    println!("wrote output/ch12/fig12_16_deim_rom.png");
    Ok(())
}
