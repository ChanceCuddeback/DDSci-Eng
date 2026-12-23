//! Section 8.8 opening: "Guaranteed margins for LQG regulators. Abstract: There
//! are none." (Doyle, 1978), checked on the inverted pendulum on a cart.
//!
//! Both loops are broken at the plant input (the force on the cart):
//!
//! * LQR, full state: `L = K (sI − A)⁻¹ B`. For any single-input LQR design,
//!   `|1 + L(iω)| ≥ 1` at every frequency (Kalman's return-difference
//!   inequality), so the Nyquist curve stays outside the unit circle around `−1`:
//!   gain margin `[1/2, ∞)`, phase margin at least 60°, `|S| ≤ 1`.
//! * LQG, cart position only: `L = K_c(s) P(s)` with plant `P = C (sI − A)⁻¹ B`
//!   and compensator `K_c = K (sI − A + BK + K_f C)⁻¹ K_f`. The Kalman filter
//!   destroys the guarantee.
//!
//! The other loops add fictitious process noise along `B` to the filter design,
//! `V_d → V_d + q² B Bᵀ` (Doyle & Stein's loop transfer recovery, LTR). For a
//! minimum-phase plant the LQG loop approaches the LQR loop as `q → ∞`. Here
//! it cannot: the cart-position transfer function `P(s)` has a right-half-plane
//! zero `z = √5` right next to the unstable pole `p ≈ 2.43`, and for *any*
//! controller that measures only `x` the interpolation constraints `S(p) = 0`,
//! `S(z) = 1` force `‖S‖∞ ≥ |z + p| / |z − p| ≈ 24` (Skogestad & Postlethwaite,
//! 2005, Ch. 5, the book's ref. \[492\]), i.e. the Nyquist curve passes within
//! `0.04` of `−1`. Full-state LQR escapes the bound because it measures more.
//!
//! The margins are cross-checked by scaling the plant input by a gain `g` and
//! testing closed-loop stability directly. The plant is open-loop unstable, so
//! the *sign* of the phase margin carries no meaning; its size is the phase
//! error the loop tolerates.
//!
//! Designs use the book's weights (`Q = I`, `R = 10⁻⁶`, `V_d = 0.04 I`,
//! `V_n = 0.0002`) on the exact model; `--book` uses Eq. 8.68 as printed.
//!
//! Run: `cargo run -p ch08-control --bin lqg_robustness [-- --book]`

use skeg_lab::Mat;
use skeg_lab::control::{Margins, StateSpace, TransferFunction, lqe, lqr, margins, peak_gain};
use skeg_lab::core::grid::logspace;
use skeg_lab::core::linalg::{diag, eigenvalues};
use skeg_lab::core::{C64, MatRef};
use skeg_lab::faer::Scale;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};

use ch08_control::{bode_panels, cart, clip_segments, figure_path, fmt_eigs};

/// One loop to compare: its name, `L(s)` and the closed-loop matrix as a
/// function of an input gain perturbation `g`.
struct Design {
    name: String,
    loop_tf: Box<dyn Fn(C64) -> C64>,
    closed_loop: Box<dyn Fn(f64) -> Mat>,
}

/// Range of input gains `g` for which the closed loop stays stable, as
/// `(lowest, highest)`, searched on a log grid over `[10⁻³, 10³]` and refined by
/// bisection; `None` if the nominal loop is not stable.
fn stable_gain_range(closed_loop: &dyn Fn(f64) -> Mat) -> anyhow::Result<Option<(f64, f64)>> {
    let is_stable = |g: f64| -> anyhow::Result<bool> {
        Ok(eigenvalues(closed_loop(g).as_ref())?
            .iter()
            .all(|l| l.re < 0.0))
    };
    if !is_stable(1.0)? {
        return Ok(None);
    }
    // Walk from g = 1 towards `limit` in factors of `step` until unstable, then
    // bisect (in log g) between the last stable and first unstable gain.
    let edge = |step: f64, limit: f64| -> anyhow::Result<f64> {
        let mut stable = 1.0;
        loop {
            let next = stable * step;
            if (step > 1.0 && next > limit) || (step < 1.0 && next < limit) {
                return Ok(limit);
            }
            if !is_stable(next)? {
                let mut unstable = next;
                for _ in 0..50 {
                    let mid = (stable * unstable).sqrt();
                    if is_stable(mid)? {
                        stable = mid;
                    } else {
                        unstable = mid;
                    }
                }
                return Ok(stable);
            }
            stable = next;
        }
    };
    Ok(Some((edge(1.0 / 1.02, 1e-3)?, edge(1.02, 1e3)?)))
}

fn lqg_closed_loop(a: MatRef<'_>, b: MatRef<'_>, c: MatRef<'_>, k: &Mat, kf: &Mat, g: f64) -> Mat {
    let n = a.nrows();
    let bk = b * k;
    let ac = a - &bk - kf * c;
    let kfc = kf * c;
    Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => a[(i, j)],
        (true, false) => -g * bk[(i, j - n)],
        (false, true) => kfc[(i - n, j)],
        (false, false) => ac[(i - n, j - n)],
    })
}

fn main() -> anyhow::Result<()> {
    let book = std::env::args().any(|a| a == "--book");
    let (a, b) = if book {
        cart().book_linear_model(true)
    } else {
        cart().linear_model(true)
    };
    let c = Mat::from_fn(1, 4, |_, j| if j == 0 { 1.0 } else { 0.0 });
    let k = lqr(
        a.as_ref(),
        b.as_ref(),
        Mat::identity(4, 4).as_ref(),
        diag(&[1e-6]).as_ref(),
    )?
    .k;
    let plant = StateSpace::new(a.clone(), b.clone(), c.clone(), Mat::zeros(1, 1))?;
    let p_tf = TransferFunction::from_ss(&plant)?;
    println!("plant P(s) = x(s)/u(s):\n{p_tf}");
    println!("zeros of P: {}", fmt_eigs(&p_tf.zeros()?));
    println!("poles of P: {}", fmt_eigs(&p_tf.poles()?));
    // ‖S‖∞ ≥ max over RHP zeros z of ∏ over RHP poles p of |z + p̄| / |z − p|.
    let rhp = |v: Vec<C64>| -> Vec<C64> { v.into_iter().filter(|x| x.re > 1e-9).collect() };
    let (rhp_zeros, rhp_poles) = (rhp(p_tf.zeros()?), rhp(p_tf.poles()?));
    let ms_bound = rhp_zeros
        .iter()
        .map(|&z| {
            rhp_poles
                .iter()
                .map(|&p| (z + p.conj()).norm() / (z - p).norm())
                .product::<f64>()
        })
        .fold(1.0, f64::max);
    println!(
        "any controller measuring only x: ‖S‖∞ ≥ {ms_bound:.2}, so min|1+L| ≤ {:.4}\n",
        1.0 / ms_bound
    );

    let mut designs = Vec::new();
    let lqr_loop = StateSpace::new(a.clone(), b.clone(), k.clone(), Mat::zeros(1, 1))?;
    let (a1, b1, k1) = (a.clone(), b.clone(), k.clone());
    designs.push(Design {
        name: "LQR (full state)".into(),
        loop_tf: Box::new(move |s| lqr_loop.eval(s)[(0, 0)]),
        closed_loop: Box::new(move |g| &a1 - (&b1 * &k1) * Scale(g)),
    });
    for q in [0.0, 1e2, 1e4] {
        let vd = Mat::identity(4, 4) * Scale(0.04) + (&b * b.transpose()) * Scale(q * q);
        let kf = lqe(
            a.as_ref(),
            Mat::identity(4, 4).as_ref(),
            c.as_ref(),
            vd.as_ref(),
            diag(&[0.0002]).as_ref(),
        )?
        .kf;
        let comp = StateSpace::new(
            &a - &b * &k - &kf * &c,
            kf.clone(),
            k.clone(),
            Mat::zeros(1, 1),
        )?;
        let plant = plant.clone();
        let (a1, b1, c1, k1) = (a.clone(), b.clone(), c.clone(), k.clone());
        designs.push(Design {
            name: if q == 0.0 {
                "LQG".into()
            } else {
                format!("LQG + LTR (q = {q:.0e})")
            },
            loop_tf: Box::new(move |s| comp.eval(s)[(0, 0)] * plant.eval(s)[(0, 0)]),
            closed_loop: Box::new(move |g| {
                lqg_closed_loop(a1.as_ref(), b1.as_ref(), c1.as_ref(), &k1, &kf, g)
            }),
        });
    }

    let omega = logspace(-3.0, 4.0, 4000);
    println!(
        "{:<22} {:>9} {:>11} {:>9} {:>20}",
        "loop", "min|1+L|", "‖S‖∞", "PM (deg)", "stable input gains"
    );
    let mut results: Vec<(&Design, Margins)> = Vec::new();
    for d in &designs {
        let m = margins(&d.loop_tf, &omega);
        let sens = |s: C64| 1.0 / (1.0 + (d.loop_tf)(s));
        let ms = peak_gain(&sens, &omega);
        let pm = m.phase_margin().map_or(f64::NAN, |c| c.value);
        let range = match stable_gain_range(&d.closed_loop)? {
            Some((lo, hi)) => format!(
                "{lo:.4} … {}",
                if hi >= 1e3 {
                    "≥1000".into()
                } else {
                    format!("{hi:.4}")
                }
            ),
            None => "unstable".into(),
        };
        println!(
            "{:<22} {:>9.4} {:>11.3} {:>9.2} {:>20}",
            d.name, m.stability.value, ms.value, pm, range
        );
        results.push((d, m));
    }
    println!("\nKalman's inequality predicts min|1+L| ≥ 1, ‖S‖∞ ≤ 1, gains 0.5 … ∞ for LQR.");

    // Bode of L and |S|, Nyquist near −1.
    let bodes: Vec<_> = designs
        .iter()
        .map(|d| skeg_lab::control::bode(&d.loop_tf, &omega))
        .collect();
    let curves: Vec<(&str, _)> = designs
        .iter()
        .zip(&bodes)
        .map(|(d, b)| (d.name.as_str(), b))
        .collect();
    let (mag, phase) = bode_panels("Loop transfer function at the plant input", &curves);

    let (xr, yr) = ((-3.0, 1.0), (-2.0, 2.0));
    let mut nyquist = LinePlot::new()
        .title("Nyquist plot near −1")
        .x_label("Re L")
        .y_label("Im L")
        .x_range(xr.0, xr.1)
        .y_range(yr.0, yr.1);
    let circle: Vec<(f64, f64)> = (0..=200)
        .map(|i| {
            let th = std::f64::consts::TAU * f64::from(i) / 200.0;
            (-1.0 + th.cos(), th.sin())
        })
        .collect();
    let (cx, cy): (Vec<f64>, Vec<f64>) = circle.into_iter().unzip();
    nyquist = nyquist.series(
        Series::line(&cx, &cy)
            .dashed()
            .color(RGBColor(120, 120, 120))
            .width(1)
            .label("|1 + L| = 1"),
    );
    let mut sens_plot = LinePlot::new()
        .title("Sensitivity |S| = 1/|1 + L|")
        .x_label("Frequency (rad/s)")
        .y_label("Magnitude (dB)")
        .log_x(true);
    for (i, (d, _)) in results.iter().enumerate() {
        let resp: Vec<C64> = omega
            .iter()
            .map(|&w| (d.loop_tf)(C64::new(0.0, w)))
            .collect();
        // Positive frequencies, then the mirror image for ω < 0.
        let mut re: Vec<f64> = resp.iter().rev().map(|z| z.re).collect();
        let mut im: Vec<f64> = resp.iter().rev().map(|z| -z.im).collect();
        re.extend(resp.iter().map(|z| z.re));
        im.extend(resp.iter().map(|z| z.im));
        for (j, (x, y)) in clip_segments(&re, &im, xr, yr).iter().enumerate() {
            let mut s = Series::line(x, y).color(PALETTE[i]);
            if j == 0 {
                s = s.label(d.name.as_str());
            }
            nyquist = nyquist.series(s);
        }
        let s_db: Vec<f64> = resp
            .iter()
            .map(|z| -20.0 * (1.0 + z).norm().log10())
            .collect();
        sens_plot = sens_plot.series(
            Series::line(&omega, &s_db)
                .color(PALETTE[i])
                .label(d.name.as_str()),
        );
    }

    nyquist = nyquist.series(
        Series::points(&[-1.0], &[0.0])
            .color(RGBColor(0, 0, 0))
            .width(4),
    );

    let path = figure_path(if book {
        "lqg_robustness_book"
    } else {
        "lqg_robustness"
    });
    Figure::new(2, 2)
        .panel_size(700, 480)
        .panel(mag)
        .panel(nyquist)
        .panel(phase)
        .panel(sens_plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
