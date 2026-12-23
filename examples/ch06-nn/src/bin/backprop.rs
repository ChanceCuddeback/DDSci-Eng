//! Section 6.3 (Fig. 6.10, Eqs. 6.13–6.20): backpropagation.
//!
//! First the book's worked example: one input `x`, one hidden node `z = a x` and an
//! output `y = b z` (linear activations, Eq. 6.18), with error `E = ½ (y₀ − y)²`
//! (Eq. 6.14). The chain rule gives (Eq. 6.19)
//! `∂E/∂a = −(y₀ − y) b x` and `∂E/∂b = −(y₀ − y) a x`, and gradient descent updates
//! `a ← a − δ ∂E/∂a`, `b ← b − δ ∂E/∂b`. Eq. 6.16 (and 6.21–6.22) print
//! `a_{k+1} = a_k + δ ∂E/∂a_k`, which would *ascend* the error: the sign should be
//! minus. The analytic gradients are checked against central finite differences and
//! against `skeg_lab_nn`'s general backpropagation on the same two-layer network.
//!
//! Then the general case (Eq. 6.20, Fig. 6.1): a 3-hidden-layer network with
//! different activations, where backpropagation must agree with finite differences
//! for every one of its weights.
//!
//! The book has no code for this section and the notebooks none either.
//!
//! Run: `cargo run -p ch06-nn --bin backprop`

use ch06_nn::figure_path;
use skeg_lab::Mat;
use skeg_lab::core::grid::linspace;
use skeg_lab::nn::{Activation, Dense, Loss, Rng, Sequential, gradient_check};
use skeg_lab::plot::plotters::style::BLACK;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};

/// `E(a, b) = ½ (y₀ − b a x)²` and its gradient (Eq. 6.19).
fn error_and_grad(a: f64, b: f64, x: f64, y0: f64) -> (f64, f64, f64) {
    let z = a * x;
    let y = b * z;
    let e = 0.5 * (y0 - y).powi(2);
    (e, -(y0 - y) * b * x, -(y0 - y) * z)
}

fn main() -> anyhow::Result<()> {
    let (x, y0) = (2.0, 1.5);
    let (mut a, mut b) = (0.2, -0.3);
    let delta = 0.1;

    // Check Eq. 6.19 at the starting point.
    let (_, ga, gb) = error_and_grad(a, b, x, y0);
    let h = 1e-6;
    let fd_a = (error_and_grad(a + h, b, x, y0).0 - error_and_grad(a - h, b, x, y0).0) / (2.0 * h);
    let fd_b = (error_and_grad(a, b + h, x, y0).0 - error_and_grad(a, b - h, x, y0).0) / (2.0 * h);
    // The same network in skeg_lab_nn: two 1×1 dense layers with zero biases. Its MSE on
    // one sample is (y − y₀)² = 2E, so its gradients are twice Eq. 6.19's.
    let one = |w: f64| Mat::from_fn(1, 1, |_, _| w);
    let mut net = Sequential::new()
        .with(Dense::from_weights(one(a), one(0.0), Activation::Linear)?)
        .with(Dense::from_weights(one(b), one(0.0), Activation::Linear)?);
    net.loss_and_grad(one(x).as_ref(), one(y0).as_ref(), Loss::Mse);
    let g = net.gradient(); // [a, bias1, b, bias2]
    println!("Gradients at (a, b) = ({a}, {b}), x = {x}, y0 = {y0}:");
    println!("  Eq. 6.19:            dE/da = {ga:+.10}, dE/db = {gb:+.10}");
    println!("  finite differences:  dE/da = {fd_a:+.10}, dE/db = {fd_b:+.10}");
    println!(
        "  skeg_lab_nn backprop / 2: dE/da = {:+.10}, dE/db = {:+.10}",
        g[0] / 2.0,
        g[2] / 2.0
    );

    // Gradient descent (Eq. 6.16 with the sign corrected).
    let mut path_a = vec![a];
    let mut path_b = vec![b];
    let mut errors = Vec::new();
    for k in 0..40 {
        let (e, ga, gb) = error_and_grad(a, b, x, y0);
        errors.push(e);
        if k < 5 || k % 10 == 0 {
            println!("  iteration {k:2}: a = {a:+.5}, b = {b:+.5}, E = {e:.3e}");
        }
        a -= delta * ga;
        b -= delta * gb;
        path_a.push(a);
        path_b.push(b);
    }
    println!("  converged to a·b·x = {:.6} (target y0 = {y0})", a * b * x);

    // Deeper network: three hidden layers of 10 (logsig, radbas, purelin, as in
    // Code 6.8) and a linear output, on random data.
    let mut rng = Rng::seed_from_u64(6);
    let mut deep = Sequential::new()
        .with(Dense::new(3, 10, Activation::Logistic, &mut rng))
        .with(Dense::new(10, 10, Activation::Radbas, &mut rng))
        .with(Dense::new(10, 10, Activation::Linear, &mut rng))
        .with(Dense::new(10, 3, Activation::Linear, &mut rng));
    let xs = Mat::from_fn(3, 50, |_, _| rng.normal());
    let ts = Mat::from_fn(3, 50, |_, _| rng.normal());
    let check = gradient_check(&mut deep, xs.as_ref(), ts.as_ref(), Loss::Mse, 1e-6);
    println!(
        "3-hidden-layer network, {} weights: backprop vs finite differences: \
         max abs error {:.2e}, relative {:.2e}",
        deep.num_params(),
        check.max_abs_error,
        check.max_rel_error
    );

    // Figure: the descent path over the error landscape's zero set a·b·x = y0.
    let mut ab = LinePlot::new()
        .title("Gradient descent on E(a, b)")
        .x_label("a")
        .y_label("b")
        .x_range(-1.5, 1.5)
        .y_range(-1.5, 1.5);
    for (k, branch) in [linspace(0.5, 1.5, 100), linspace(-1.5, -0.5, 100)]
        .into_iter()
        .enumerate()
    {
        let bs: Vec<f64> = branch.iter().map(|&a| y0 / (a * x)).collect();
        let s = Series::line(&branch, &bs).color(BLACK);
        ab = ab.series(if k == 0 {
            s.label("E = 0 (a b x = y0)")
        } else {
            s
        });
    }
    ab = ab
        .series(
            Series::line(&path_a, &path_b)
                .label("path")
                .color(PALETTE[1]),
        )
        .series(Series::points(&path_a, &path_b).color(PALETTE[1]).width(3));
    let it: Vec<f64> = (0..errors.len()).map(|k| k as f64).collect();
    let err = LinePlot::new()
        .title("E = (y0 - y)^2 / 2")
        .x_label("iteration")
        .y_label("E")
        .log_y(true)
        .series(Series::line(&it, &errors).width(2));
    let path = figure_path("backprop.png");
    Figure::new(1, 2)
        .panel_size(560, 480)
        .panel(ab)
        .panel(err)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
