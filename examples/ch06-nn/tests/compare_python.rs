//! Compare the Chapter 6 implementations with NumPy and Keras
//! (`py/ch06_nn_reference.py`). Run `pixi run test-ref` (exports the arrays, then
//! runs ignored tests); for the Keras arrays run the script once in the `ml`
//! environment: `pixi run -e ml python py/ch06_nn_reference.py [--train]`.
//!
//! Everything random is fixed on the Python side (weights, inputs, targets), so the
//! forward passes, losses, gradients and optimizer steps must agree to round-off.
//! Full training runs are only compared statistically (`letters_cnn_accuracy_*`).

use ch06_nn::load_dog_cat;
use skeg_lab::Mat;
use skeg_lab::core::linalg::{hstack, pinv};
use skeg_lab::nn::{Activation, Adam, Conv2d, Dense, ImageShape, Loss, MaxPool2d, Sequential, Sgd};
use skeg_lab::sparse::{LassoOptions, lasso};
use skeg_lab_examples::{reference_array, workspace_root};

/// A reference array as a `Mat` (1-D arrays become a column).
fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(name);
    let r = shape[0];
    let c = shape.get(1).copied().unwrap_or(1);
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

fn reference_vec(name: &str) -> Vec<f64> {
    reference_array(name).1
}

fn has_reference(name: &str) -> bool {
    workspace_root()
        .join("output")
        .join("reference")
        .join(format!("{name}.npy"))
        .exists()
}

/// `max |got − want| / max |want|`.
fn rel_err(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let num = got
        .iter()
        .zip(want)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    let den = want.iter().fold(0.0f64, |m, b| m.max(b.abs()));
    num / den
}

fn entries(m: &Mat) -> Vec<f64> {
    (0..m.ncols())
        .flat_map(|j| (0..m.nrows()).map(move |i| m[(i, j)]))
        .collect()
}

/// Reads matrices off a flat parameter vector in `Sequential::params` order.
struct Reader<'a> {
    p: &'a [f64],
    k: usize,
}

impl Reader<'_> {
    fn take(&mut self, r: usize, c: usize) -> Mat {
        let m = Mat::from_fn(r, c, |i, j| self.p[self.k + i + j * r]);
        self.k += r * c;
        m
    }

    fn dense(&mut self, i: usize, o: usize, f: Activation) -> Dense {
        let w = self.take(o, i);
        let b = self.take(o, 1);
        Dense::from_weights(w, b, f).unwrap()
    }
}

/// Rebuild the Python test networks from the flat parameter vector.
fn network(name: &str) -> (Sequential, Mat, Mat, Loss) {
    let p = reference_vec(&format!("ch06_{name}_params"));
    let x = reference(&format!("ch06_{name}_x"));
    let t = reference(&format!("ch06_{name}_t"));
    let mut r = Reader { p: &p, k: 0 };
    let (net, loss) = match name {
        "cls" => (
            Sequential::new()
                .with(r.dense(4, 5, Activation::Tanh))
                .with(r.dense(5, 6, Activation::Logistic))
                .with(r.dense(6, 3, Activation::Softmax)),
            Loss::CrossEntropy,
        ),
        "reg" => (
            Sequential::new()
                .with(r.dense(3, 4, Activation::Relu))
                .with(r.dense(4, 4, Activation::Radbas))
                .with(r.dense(4, 2, Activation::Linear)),
            Loss::Mse,
        ),
        "cnn" => {
            let shape = ImageShape::new(2, 7, 6);
            let (w, b) = (r.take(3, 18), r.take(3, 1));
            let conv = Conv2d::from_weights(shape, 3, w, b, Activation::Relu).unwrap();
            let pool = MaxPool2d::new(conv.output_shape(), 2);
            let head = r.dense(12, 4, Activation::Softmax);
            (
                Sequential::new().with(conv).with(pool).with(head),
                Loss::CrossEntropy,
            )
        }
        _ => unreachable!(),
    };
    assert_eq!(net.num_params(), p.len());
    (net, x, t, loss)
}

fn check_network(name: &str, prefix: &str) {
    let (mut net, x, t, loss) = network(name);
    let p0 = net.params();
    let value = net.loss_and_grad(x.as_ref(), t.as_ref(), loss);
    let y = net.predict(x.as_ref());

    let e = rel_err(&entries(&y), &reference_vec(&format!("{prefix}{name}_y")));
    println!("{prefix}{name}: outputs {e:.2e}");
    assert!(e < 1e-13);
    let want = reference_vec(&format!("{prefix}{name}_loss"))[0];
    let e = (value - want).abs() / want.abs();
    println!("{prefix}{name}: loss {e:.2e}");
    assert!(e < 1e-13);
    let e = rel_err(
        &net.gradient(),
        &reference_vec(&format!("{prefix}{name}_grad")),
    );
    println!("{prefix}{name}: gradient {e:.2e}");
    assert!(e < 1e-12);

    // Optimizer steps: NumPy takes 3 full-batch steps, Keras 1.
    let steps = if prefix.contains("keras") { 1 } else { 3 };
    let suffix = |s: &str| format!("{prefix}{name}_{s}{steps}");
    net.set_params(&p0);
    let mut sgd = Sgd::with_momentum(0.1, 0.9);
    for _ in 0..steps {
        net.train_step(x.as_ref(), t.as_ref(), loss, &mut sgd);
    }
    let e = rel_err(&net.params(), &reference_vec(&suffix("sgdm")));
    println!("{prefix}{name}: SGD momentum × {steps} {e:.2e}");
    assert!(e < 1e-13);
    net.set_params(&p0);
    let mut adam = Adam::new(0.01);
    for _ in 0..steps {
        net.train_step(x.as_ref(), t.as_ref(), loss, &mut adam);
    }
    // Compare the update w − w0. Keras computes the bias correction
    // √(1 − β₂ᵗ) / (1 − β₁ᵗ) with β₁, β₂ rounded to float32 (they pass through
    // `ops.cast` of a Python float), which scales its step by 1 − 6.7e-6 at t = 1.
    let step = |w: &[f64]| -> Vec<f64> { w.iter().zip(&p0).map(|(a, b)| a - b).collect() };
    let e = rel_err(&step(&net.params()), &step(&reference_vec(&suffix("adam"))));
    println!("{prefix}{name}: Adam × {steps} (update) {e:.2e}");
    assert!(e < if steps == 1 { 1e-5 } else { 1e-12 });
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn dense_and_conv_networks_match_numpy() {
    for name in ["cls", "reg", "cnn"] {
        check_network(name, "ch06_");
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run -e ml python py/ch06_nn_reference.py`"]
fn dense_and_conv_networks_match_keras() {
    if !has_reference("ch06_keras_cls_y") {
        println!("no Keras reference arrays; run the script in the `ml` environment");
        return;
    }
    for name in ["cls", "reg", "cnn"] {
        check_network(name, "ch06_keras_");
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref` and the book data"]
fn one_layer_linear_classifier_matches_numpy() {
    let (dog, cat) = load_dog_cat().unwrap();
    let train = hstack(&[dog.subcols(0, 60), cat.subcols(0, 60)]);
    let test = hstack(&[dog.subcols(60, 20), cat.subcols(60, 20)]);
    let label = Mat::from_fn(1, 120, |_, j| if j < 60 { 1.0 } else { -1.0 });
    let a = &label * pinv(train.as_ref()).unwrap();
    let e = rel_err(&entries(&a), &reference_vec("ch06_pinv_A"));
    println!("pinv weights: {e:.2e}");
    assert!(e < 1e-8);
    let scores = &a * &test;
    let e = rel_err(&entries(&scores), &reference_vec("ch06_pinv_test_scores"));
    println!("pinv test scores: {e:.2e}");
    assert!(e < 1e-8);

    // The notebook's `Lasso()` (alpha = 1, intercept, no standardization). Its
    // tolerance (1e-4 duality gap) is loose, so agreement is only ~1e-3.
    let y: Vec<f64> = (0..120).map(|j| label[(0, j)]).collect();
    let fit = lasso(train.transpose(), &y, 1.0, &LassoOptions::default()).unwrap();
    let want = reference_vec("ch06_lasso_coef");
    let e = rel_err(&fit.coef, &want);
    let nz = |v: &[f64]| v.iter().filter(|c| c.abs() > 0.0).count();
    println!(
        "LASSO coefficients: {e:.2e}; nonzeros {} vs {}",
        nz(&fit.coef),
        nz(&want)
    );
    assert!(e < 1e-2);
}
