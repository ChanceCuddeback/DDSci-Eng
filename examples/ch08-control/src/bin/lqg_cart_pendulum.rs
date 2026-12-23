//! Section 8.7, Fig. 8.18: LQG (Kalman filter + LQR) stabilizing the inverted
//! pendulum on the full nonlinear system, with only a noisy cart-position sensor.
//!
//! The book uses Simulink; here the plant, estimator and controller are integrated
//! together with RK4, holding the random disturbance and noise constant over each
//! step. The reference cart position steps from 0 to 1 at t = 10.
//!
//! **Model choice.** Unlike the other Chapter 8 examples, this one designs with the
//! *exact* Jacobian by default. LQG designed on the book's Eq. 8.68 (sign error in
//! `A[1,2]`) is unstable on the real plant: one closed-loop eigenvalue is about +4.0,
//! while LQR alone tolerates the same error. LQG has no guaranteed robustness
//! margins (Doyle, 1978), which motivates Section 8.8. Pass `--book` to see it diverge.
//!
//! **Noise.** The book gives `Vd = 0.04 I`, `Vn = 0.0002` but not how its Simulink
//! noise blocks turn them into signals. Here each is an independent Gaussian sample
//! per 1 ms step (held over the step). The state disturbance then makes the cart
//! wander noticeably more than in Fig. 8.18; `--no-disturbance` gives a plot much
//! closer to the book's clean step response.
//!
//! Flags: `--no-disturbance`, `--no-noise` switch off either random input.
//!
//! Run: `cargo run -p ch08-control --bin lqg_cart_pendulum [-- --book]`

use std::f64::consts::PI;

use skeg_lab::Mat;
use skeg_lab::control::{lqe, lqr};
use skeg_lab::core::linalg::diag;
use skeg_lab::dynamics::systems::CartPendulum;
use skeg_lab::dynamics::{Dynamics, rk4_step};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};

use ch08_control::{STATE_LABELS, cart, every, feedback, randn, rng};

/// Plant state `x` (4) followed by the estimate `ẑ` (4) of the deviation from upright.
/// Inputs held over each step: disturbance `w_d` (4), sensor noise `w_n`, reference `r`.
struct Lqg {
    plant: CartPendulum,
    a: Mat,
    b: Mat,
    k: Mat,
    kf: Mat,
}

impl Lqg {
    /// Control from the estimate: `u = −K (ẑ − [r, 0, 0, 0])`.
    fn control(&self, zhat: &[f64], r: f64) -> f64 {
        feedback(&self.k, zhat, &[r, 0.0, 0.0, 0.0])
    }
}

impl Dynamics for Lqg {
    fn state_dim(&self) -> usize {
        8
    }
    fn input_dim(&self) -> usize {
        6
    }
    fn rhs(&self, t: f64, s: &[f64], w: &[f64], ds: &mut [f64]) {
        let (x, zhat) = s.split_at(4);
        let (w_d, w_n, r) = (&w[..4], w[4], w[5]);
        let u = self.control(zhat, r);

        // Nonlinear plant plus additive disturbance.
        self.plant.rhs(t, x, &[u], &mut ds[..4]);
        for (d, w) in ds[..4].iter_mut().zip(w_d) {
            *d += w;
        }
        // Kalman filter on the linear model: ż = Aẑ + Bu + Kf (y − Cẑ), y = x₁ + noise.
        let innovation = x[0] + w_n - zhat[0];
        for i in 0..4 {
            let az: f64 = (0..4).map(|j| self.a[(i, j)] * zhat[j]).sum();
            ds[4 + i] = az + self.b[(i, 0)] * u + self.kf[(i, 0)] * innovation;
        }
    }
}

fn main() -> anyhow::Result<()> {
    let flag = |f: &str| std::env::args().any(|a| a == f);
    let book = flag("--book");
    // Experiment switches: drop the state disturbance and/or the sensor noise.
    let d_scale = if flag("--no-disturbance") { 0.0 } else { 1.0 };
    let n_scale = if flag("--no-noise") { 0.0 } else { 1.0 };
    let (a, b) = if book {
        cart().book_linear_model(true)
    } else {
        cart().linear_model(true)
    };
    println!(
        "Designing on the {} model",
        if book {
            "book's Eq. 8.68"
        } else {
            "exact linearized"
        }
    );
    let c = Mat::from_fn(1, 4, |_, j| if j == 0 { 1.0 } else { 0.0 });

    // Weights from the book: Q = I, R = 1e-6, Vd = 0.04 I, Vn = 0.0002.
    let k = lqr(
        a.as_ref(),
        b.as_ref(),
        Mat::identity(4, 4).as_ref(),
        diag(&[1e-6]).as_ref(),
    )?
    .k;
    let vd = Mat::identity(4, 4) * skeg_lab::faer::Scale(0.04);
    let vn = 0.0002;
    let kf = lqe(
        a.as_ref(),
        Mat::identity(4, 4).as_ref(),
        c.as_ref(),
        vd.as_ref(),
        diag(&[vn]).as_ref(),
    )?
    .kf;
    let sys = Lqg {
        plant: cart(),
        a,
        b,
        k,
        kf,
    };

    let dt = 0.001;
    let n = 50_000;
    let mut rng = rng(3);
    let w_d = randn(4, n, &mut rng);
    let w_n = randn(1, n, &mut rng);

    // Start near upright: x0 = [0, 0, 3.14, 0]; the estimator starts at the fixed point.
    // The book's x0 uses θ = 3.14, deliberately just off π.
    #[expect(
        clippy::approx_constant,
        reason = "the book starts at θ = 3.14 on purpose"
    )]
    let mut s = vec![0.0, 0.0, 3.14, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut t_hist = Vec::with_capacity(n);
    let mut x_hist: [Vec<f64>; 4] = Default::default();
    let mut y_hist = Vec::with_capacity(n);
    let mut xhat_hist = Vec::with_capacity(n);
    for step in 0..n {
        let t = step as f64 * dt;
        let r = if t >= 10.0 { 1.0 } else { 0.0 };
        let noise = n_scale * vn.sqrt() * w_n[(0, step)];
        let sd = d_scale * 0.04f64.sqrt();
        let inputs = [
            sd * w_d[(0, step)],
            sd * w_d[(1, step)],
            sd * w_d[(2, step)],
            sd * w_d[(3, step)],
            noise,
            r,
        ];
        t_hist.push(t);
        for i in 0..4 {
            x_hist[i].push(s[i]);
        }
        y_hist.push(s[0] + noise);
        xhat_hist.push(s[4]);
        s = rk4_step(&sys, t, &s, &inputs, dt);
        if s.iter().any(|v| !v.is_finite() || v.abs() > 1e4) {
            println!("Simulation diverged at t = {t:.2}; plotting up to that point.");
            break;
        }
    }
    let theta_err = x_hist[2]
        .iter()
        .map(|th| (th - PI).abs())
        .fold(0.0, f64::max);
    println!(
        "max |θ − π| = {theta_err:.4} rad; final cart position {:.3}",
        x_hist[0].last().unwrap()
    );

    let thin = 20;
    let t = every(&t_hist, thin);
    let mut states = LinePlot::new()
        .title("LQG on the nonlinear system (Fig. 8.18)")
        .x_label("Time")
        .y_label("State");
    for i in 0..4 {
        states = states.series(Series::line(&t, &every(&x_hist[i], thin)).label(STATE_LABELS[i]));
    }
    let meas = LinePlot::new()
        .title("Cart position: measured, true, estimated")
        .x_label("Time")
        .y_label("x")
        .series(
            Series::line(&t, &every(&y_hist, thin))
                .color(RGBColor(170, 170, 170))
                .width(1)
                .label("y (measured)"),
        )
        .series(
            Series::line(&t, &every(&x_hist[0], thin))
                .color(RGBColor(0, 0, 0))
                .label("x (true)"),
        )
        .series(
            Series::line(&t, &every(&xhat_hist, thin))
                .color(PALETTE[0])
                .dashed()
                .label("x̂ (KF)"),
        );
    let name = if book {
        "lqg_cart_pendulum_book.png"
    } else {
        "lqg_cart_pendulum.png"
    };
    let path = skeg_lab_examples::output_path("ch08", name);
    Figure::new(2, 1)
        .panel_size(1000, 420)
        .panel(states)
        .panel(meas)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
