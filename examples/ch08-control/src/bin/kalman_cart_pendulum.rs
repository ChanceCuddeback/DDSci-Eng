//! Section 8.7, Figs. 8.15–8.16: Kalman filter for the cart-pendulum in the
//! (stable) pendulum-down position, estimating the full state from a noisy
//! measurement of the cart position only.
//!
//! Run: `cargo run -p ch08-control --bin kalman_cart_pendulum`

use skeg_lab::Mat;
use skeg_lab::control::{StateSpace, lqe, lsim, obsv};
use skeg_lab::core::linalg::{diag, eigenvalues, hstack, rank};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};

use ch08_control::{STATE_LABELS, figure_path, fmt_eigs, linear_model, randn, rng};

fn main() -> anyhow::Result<()> {
    let (a, b) = linear_model(false); // pendulum down
    let c = Mat::from_fn(1, 4, |_, j| if j == 0 { 1.0 } else { 0.0 }); // measure cart position
    println!(
        "rank(obsv(A, C)) = {}",
        rank(obsv(a.as_ref(), c.as_ref()).as_ref(), None)?
    );

    // Disturbance and noise covariances, and the Kalman filter.
    let vd = Mat::identity(4, 4);
    let vn = diag(&[1.0]);
    let kf = lqe(
        a.as_ref(),
        Mat::identity(4, 4).as_ref(),
        c.as_ref(),
        vd.as_ref(),
        vn.as_ref(),
    )?;
    println!(
        "Kf = {:.4?}  (book: [1.9222, 1.3474, -0.6182, -1.8016])",
        (0..4).map(|i| kf.kf[(i, 0)]).collect::<Vec<_>>()
    );
    println!(
        "Estimator poles: {}",
        fmt_eigs(&eigenvalues((&a - &kf.kf * &c).as_ref())?)
    );

    // Augmented inputs [u; w_d (4); w_n]: disturbances enter the state, noise only the output.
    let b_aug = hstack(&[
        b.as_ref(),
        Mat::identity(4, 4).as_ref(),
        Mat::zeros(4, 1).as_ref(),
    ]);
    let d_aug = Mat::from_fn(1, 6, |_, j| if j == 5 { 1.0 } else { 0.0 });
    let sys_meas = StateSpace::new(a.clone(), b_aug.clone(), c.clone(), d_aug)?;
    let sys_truth = StateSpace::new(a.clone(), b_aug, Mat::identity(4, 4), Mat::zeros(4, 6))?;
    let b_kf = hstack(&[b.as_ref(), kf.kf.as_ref()]);
    let sys_kf = StateSpace::new(
        &a - &kf.kf * &c,
        b_kf,
        Mat::identity(4, 4),
        Mat::zeros(4, 2),
    )?;

    // Inputs: impulses of area ±20 at t = 1 and t = 15, plus random disturbance and noise.
    let dt = 0.01;
    let n = 5000;
    let t: Vec<f64> = (0..n).map(|k| k as f64 * dt).collect();
    let mut rng = rng(0);
    let w_d = randn(4, n, &mut rng); // sqrt(Vd) = I
    let w_n = randn(1, n, &mut rng); // sqrt(Vn) = 1
    let u_aug = Mat::from_fn(6, n, |i, k| match i {
        0 if k == 100 => 20.0 / dt,
        0 if k == 1500 => -20.0 / dt,
        0 => 0.0,
        1..=4 => w_d[(i - 1, k)],
        _ => w_n[(0, k)],
    });
    let zero = [0.0; 4];
    let y = lsim(&sys_meas, u_aug.as_ref(), dt, &zero)?.output(0);
    let truth = lsim(&sys_truth, u_aug.as_ref(), dt, &zero)?;
    let u_kf = Mat::from_fn(2, n, |i, k| if i == 0 { u_aug[(0, k)] } else { y[k] });
    let est = lsim(&sys_kf, u_kf.as_ref(), dt, &zero)?;

    let rmse = |i: usize| {
        let (xt, xh) = (truth.state(i), est.state(i));
        (xt.iter()
            .zip(&xh)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt()
    };
    println!(
        "RMS estimation error per state: {:.3?}",
        (0..4).map(rmse).collect::<Vec<_>>()
    );

    let gray = RGBColor(160, 160, 160);
    let fig_8_15 = LinePlot::new()
        .title("Measurement (Fig. 8.15)")
        .x_label("Time")
        .y_label("Measurement")
        .series(
            Series::line(&t, &y)
                .color(gray)
                .width(1)
                .label("y (measured)"),
        )
        .series(
            Series::line(&t, &truth.state(0))
                .color(RGBColor(0, 0, 0))
                .label("y (no noise)"),
        )
        .series(
            Series::line(&t, &est.state(0))
                .color(PALETTE[0])
                .label("y (KF estimate)"),
        );
    let mut fig_8_16 = LinePlot::new()
        .title("True (solid) and estimated (dashed) states (Fig. 8.16)")
        .x_label("Time")
        .y_label("State");
    for i in 0..4 {
        fig_8_16 = fig_8_16
            .series(
                Series::line(&t, &truth.state(i))
                    .color(PALETTE[i])
                    .width(1)
                    .label(STATE_LABELS[i]),
            )
            .series(Series::line(&t, &est.state(i)).color(PALETTE[i]).dashed());
    }
    let path = figure_path("kalman_cart_pendulum");
    Figure::new(2, 1)
        .panel_size(1000, 420)
        .panel(fig_8_15)
        .panel(fig_8_16)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
