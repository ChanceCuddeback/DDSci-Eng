//! Section 6.6 (Codes 6.7–6.9, Figs. 6.14–6.17): a neural network learns the
//! Lorenz flow map `x_k ↦ x_{k+1}` over `Δt = 0.01` (Eq. 6.31, `σ = 10`, `ρ = 28`,
//! `β = 8/3`) and is then iterated from new initial conditions to predict whole
//! trajectories.
//!
//! Training data (Code 6.7): 100 trajectories over `t ∈ [0, 8]` from initial
//! conditions uniform on `[−15, 15]³`, giving 80 000 input/output pairs. The book
//! integrates with `ode45` at tolerances `1e-10`; here RK4 with 10 steps per sample
//! (`dt = 10⁻³`) is used.
//!
//! Network (Code 6.8): `feedforwardnet([10 10 10])` with `logsig`, `radbas` and
//! `purelin` hidden layers and a linear output layer of 3. As MATLAB does by
//! default, states are scaled to `[−1, 1]` (`mapminmax`, one scaling for inputs and
//! outputs here, so the map can be iterated in scaled coordinates). MATLAB trains
//! with Levenberg–Marquardt for up to 1000 epochs with early stopping on a random
//! validation split. Here Adam trains on mini-batches of 256 for 600 epochs
//! (`--iters N`), with the learning rate stepped down from 10⁻³ to 3·10⁻⁴ and
//! 10⁻⁴; or, with `--lbfgs`, full-batch L-BFGS (`skeg_lab_regression::lbfgs`, default
//! 1000 iterations), which in about the same time gets a loss ten times higher.
//! The book reports a mean squared error "on the order of 10⁻⁵"
//! (Fig. 6.15b), presumably in the original units (MATLAB reverses `mapminmax`
//! before computing performance); the scaled and original-unit errors are both
//! printed.
//!
//! Prediction (Code 6.9): the trained map is iterated 800 times from two new
//! random initial conditions and compared with the true trajectories. As in
//! Fig. 6.17, a prediction tracks the truth for a while and then, the system being
//! chaotic, departs from it; how long depends on the training run. With the
//! defaults the one-step error is 8.4·10⁻⁷ in scaled units (1.2·10⁻³ in the
//! original ones) and both predictions stay within 5 of the truth until
//! `t ≈ 3.8`; the book's stay close until `t ≈ 5.5` and for the whole window.
//! With `--lbfgs` the one-step error is 9.8·10⁻⁶ (scaled) and the predictions
//! part from the truth by `t ≈ 0.1–0.2`.
//!
//! The notebook (`CH06_SEC06_1_NNLorenz`) does not run: its last layer has 10
//! outputs for 3-dimensional targets, it trains a regression with
//! `categorical_crossentropy`, its custom activations call `K.eval` (which breaks
//! gradients), and it has no prediction step.
//!
//! Run: `cargo run --release -p ch06-nn --bin lorenz_nn [-- --iters N] [--lbfgs] [--seed N]`

use ch06_nn::{figure_path, row};
use skeg_lab::Mat;
use skeg_lab::dynamics::rk4;
use skeg_lab::dynamics::systems::Lorenz;
use skeg_lab::nn::{Activation, Adam, Dense, FitOptions, Loss, MinMaxScaler, Rng, Sequential};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Plot3d, Series, Series3d};
use skeg_lab::regression::{LbfgsOptions, lbfgs};

const DT: f64 = 0.01;
const STEPS: usize = 800; // T = 8

/// `3 × (STEPS + 1)` trajectory sampled every `DT`.
fn trajectory(x0: &[f64]) -> Mat {
    let sub = 10;
    let traj = rk4(&Lorenz::default(), x0, DT / sub as f64, STEPS * sub);
    Mat::from_fn(3, STEPS + 1, |i, k| traj.x[k * sub][i])
}

/// Every 4th sample of row `i` (the NN prediction is drawn as dots, as in Fig. 6.16).
fn every(x: &Mat, i: usize) -> Vec<f64> {
    (0..x.ncols()).step_by(4).map(|k| x[(i, k)]).collect()
}

fn random_ic(rng: &mut Rng) -> [f64; 3] {
    [0; 3].map(|_| 30.0 * (rng.uniform() - 0.5))
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let use_lbfgs = args.iter().any(|a| a == "--lbfgs");
    let default = if use_lbfgs { 1000 } else { 600 };
    let iters: usize = arg("--iters").map_or(Ok(default), |s| s.parse())?;
    let seed: u64 = arg("--seed").map_or(Ok(123), |s| s.parse())?;

    // Code 6.7: training trajectories.
    let mut rng = Rng::seed_from_u64(seed);
    let trajs: Vec<Mat> = (0..100).map(|_| trajectory(&random_ic(&mut rng))).collect();
    // Test initial conditions from their own stream, the same for every training mode.
    let mut test_rng = Rng::seed_from_u64(seed.wrapping_add(1));
    let n = 100 * STEPS;
    let input = Mat::from_fn(3, n, |i, k| trajs[k / STEPS][(i, k % STEPS)]);
    let output = Mat::from_fn(3, n, |i, k| trajs[k / STEPS][(i, k % STEPS + 1)]);
    println!("training pairs: {n}");

    let mut fig = Plot3d::new()
        .title("Training trajectories (Fig. 6.14)")
        .axis_labels("x", "y", "z")
        .view(-1.97, 0.31);
    let red = RGBColor(220, 0, 0);
    for (k, t) in trajs.iter().enumerate() {
        fig = fig
            .series(Series3d::line(&row(t, 0), &row(t, 1), &row(t, 2)).color(PALETTE[k % 6]))
            .series(Series3d::points(&[t[(0, 0)]], &[t[(1, 0)]], &[t[(2, 0)]]).color(red));
    }
    let path = figure_path("lorenz_training_data.png");
    Figure::new(1, 1)
        .panel_size(800, 700)
        .panel(fig)
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Code 6.8: the network, on states scaled to [−1, 1].
    let scaler = MinMaxScaler::fit(input.as_ref());
    let (xs, ys) = (
        scaler.transform(input.as_ref()),
        scaler.transform(output.as_ref()),
    );
    let mut net = Sequential::new()
        .with(Dense::new(3, 10, Activation::Logistic, &mut rng))
        .with(Dense::new(10, 10, Activation::Radbas, &mut rng))
        .with(Dense::new(10, 10, Activation::Linear, &mut rng))
        .with(Dense::new(10, 3, Activation::Linear, &mut rng));
    println!(
        "network 3-10-10-10-3 (logsig, radbas, purelin, purelin): {} weights",
        net.num_params()
    );

    let curve = skeg_lab_examples::timed("training", || -> anyhow::Result<Vec<f64>> {
        if use_lbfgs {
            let mut curve = Vec::new();
            let w0 = net.params();
            let opts = LbfgsOptions {
                max_iter: iters,
                gtol: 1e-12,
                ftol: 0.0,
                ..LbfgsOptions::default()
            };
            let fit = lbfgs(
                |w, g| {
                    net.set_params(w);
                    let v = net.loss_and_grad(xs.as_ref(), ys.as_ref(), Loss::Mse);
                    g.copy_from_slice(&net.gradient());
                    curve.push(v);
                    v
                },
                &w0,
                &opts,
            );
            net.set_params(&fit.x);
            println!(
                "L-BFGS: {} iterations, {} evaluations",
                fit.iterations, fit.evaluations
            );
            Ok(curve)
        } else {
            // Adam on mini-batches of 256, the learning rate stepped down from 1e-3
            // to 3e-4 after half the epochs and to 1e-4 after three quarters.
            let mut adam = Adam::new(1e-3);
            let mut curve = Vec::new();
            for (lr, epochs) in [
                (1e-3, iters / 2),
                (3e-4, iters / 4),
                (1e-4, iters - 3 * (iters / 4)),
            ] {
                adam.learning_rate = lr;
                let opts = FitOptions {
                    loss: Loss::Mse,
                    epochs,
                    batch_size: Some(256),
                    ..FitOptions::default()
                };
                let h = net.fit(xs.as_ref(), ys.as_ref(), &opts, &mut adam, &mut rng)?;
                curve.extend(h.train_loss);
            }
            Ok(curve)
        }
    })?;
    let mse_scaled = net.loss(xs.as_ref(), ys.as_ref(), Loss::Mse);
    let pred = scaler.inverse_transform(net.predict(xs.as_ref()).as_ref());
    let mse = Loss::Mse.value(pred.as_ref(), output.as_ref());
    println!("one-step MSE: {mse_scaled:.3e} (scaled to [-1, 1]), {mse:.3e} (original units)");

    let k: Vec<f64> = (1..=curve.len()).map(|k| k as f64).collect();
    let perf = LinePlot::new()
        .title("Training performance (cf. Fig. 6.15b)")
        .x_label(if use_lbfgs {
            "function evaluation"
        } else {
            "epoch"
        })
        .y_label("MSE (scaled states)")
        .log_y(true)
        .series(Series::line(&k, &curve).width(2));
    let path = figure_path("lorenz_nn_training.png");
    Figure::new(1, 1)
        .panel_size(700, 460)
        .panel(perf)
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Code 6.9: iterate the learned map from two new initial conditions.
    let t: Vec<f64> = (0..=STEPS).map(|k| k as f64 * DT).collect();
    let mut view = Plot3d::new()
        .title("Lorenz (lines) vs NN prediction (dots), Fig. 6.16")
        .axis_labels("x", "y", "z")
        .view(-1.97, 0.31);
    let mut series_panels = Vec::new();
    for (c, &color) in PALETTE.iter().enumerate().take(2) {
        let x0 = random_ic(&mut test_rng);
        let truth = trajectory(&x0);
        let mut state = scaler.transform(Mat::from_fn(3, 1, |i, _| x0[i]).as_ref());
        let mut nn = Mat::zeros(3, STEPS + 1);
        for kk in 0..=STEPS {
            let s = scaler.inverse_transform(state.as_ref());
            for i in 0..3 {
                nn[(i, kk)] = s[(i, 0)];
            }
            state = net.predict(state.as_ref());
        }
        let err: Vec<f64> = (0..=STEPS)
            .map(|kk| {
                (0..3)
                    .map(|i| (nn[(i, kk)] - truth[(i, kk)]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let diverge = err.iter().position(|&e| e > 5.0).map_or(8.0, |kk| t[kk]);
        println!(
            "IC {} = ({:+.2}, {:+.2}, {:+.2}): error > 5 first at t = {diverge:.2}",
            c + 1,
            x0[0],
            x0[1],
            x0[2]
        );
        view = view
            .series(
                Series3d::line(&row(&truth, 0), &row(&truth, 1), &row(&truth, 2))
                    .color(color)
                    .width(2),
            )
            .series(
                Series3d::points(&every(&nn, 0), &every(&nn, 1), &every(&nn, 2))
                    .color(color)
                    .width(2),
            )
            .series(Series3d::points(&x0[..1], &x0[1..2], &x0[2..]).color(red));
        for (i, name) in ["x(t)", "y(t)", "z(t)"].into_iter().enumerate() {
            series_panels.push(
                LinePlot::new()
                    .title(format!("IC {}: {name}", c + 1))
                    .x_label("t")
                    .series(
                        Series::line(&t, &row(&truth, i))
                            .label("Lorenz")
                            .color(PALETTE[0])
                            .width(2),
                    )
                    .series(
                        Series::line(&t, &row(&nn, i))
                            .label("NN")
                            .color(PALETTE[1])
                            .dashed(),
                    ),
            );
        }
    }
    let path = figure_path("lorenz_nn_prediction_3d.png");
    Figure::new(1, 1)
        .panel_size(800, 700)
        .panel(view)
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Fig. 6.17: columns are the two initial conditions.
    let mut fig = Figure::new(3, 2).panel_size(560, 260);
    for i in 0..3 {
        for c in 0..2 {
            fig = fig.panel(series_panels[c * 3 + i].clone());
        }
    }
    let path = figure_path("lorenz_nn_prediction.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
