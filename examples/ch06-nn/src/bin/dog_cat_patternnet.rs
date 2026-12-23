//! Section 6.2 (Code 6.2, Figs. 6.6–6.7): a network with a nonlinear transfer
//! function classifies dogs and cats. One hidden layer of two `tanh` nodes feeds a
//! two-node softmax output, `y = [1 0]ᵀ` for dog and `[0 1]ᵀ` for cat (Eq. 6.12),
//! trained with cross-entropy on 40 dogs and 40 cats; the other 40 of each are
//! withheld.
//!
//! This follows what MATLAB's `patternnet(2, 'trainscg')` does behind Code 6.2:
//! inputs scaled row-wise to `[−1, 1]` (`mapminmax`), a random 15% of the training
//! images held out for validation, and training stopped once the validation loss
//! has not improved for 6 epochs (`max_fail`), keeping the best weights. MATLAB
//! trains with scaled conjugate gradients (`trainscg`); here full-batch L-BFGS
//! (`skeg_lab_regression::lbfgs`, another quasi-Newton-like method) runs for up to 200
//! iterations and the weights with the lowest validation loss seen are kept, which
//! is early stopping without the stop. `--no-validation` trains on all 80
//! training images instead. MATLAB also holds out a 15% test
//! split from the training images, which is left out here since the withheld
//! images serve that purpose. The notebook does not implement this section
//! ("To be implemented: Python version of Matlab's `patternnet()`").
//!
//! The book reports 100% on the training images and 85% (6 errors) on the withheld
//! ones. With only 80 training images the withheld accuracy depends on the random
//! initialization and split (`--seed N`): over seeds 1–8 it ranges from 74% to 85%
//! (78% for the default seed 1), with 96–100% on the training images; seed 7 stalls
//! at chance (cross-entropy ln 2, both tanh units saturated after the first
//! L-BFGS step).
//!
//! Run: `cargo run --release -p ch06-nn --bin dog_cat_patternnet [-- --no-validation] [--seed N]`

use ch06_nn::{figure_path, load_dog_cat};
use skeg_lab::core::linalg::hstack;
use skeg_lab::nn::{
    Activation, Dense, Loss, MinMaxScaler, Rng, Sequential, accuracy, argmax_columns, one_hot,
    select_columns,
};
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab::regression::{LbfgsOptions, lbfgs};

fn bars(title: &str, y: &[f64]) -> LinePlot {
    let x: Vec<f64> = (1..=y.len()).map(|k| k as f64).collect();
    LinePlot::new()
        .title(title)
        .y_range(0.0, 1.05)
        .series(Series::bars(&x, y).color(PALETTE[0]))
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let all_data = args.iter().any(|a| a == "--no-validation");
    let seed = args
        .iter()
        .position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1))
        .map_or(Ok(1), |s| s.parse())?;

    let (dog, cat) = load_dog_cat()?;
    let x = hstack(&[dog.subcols(0, 40), cat.subcols(0, 40)]);
    let x2 = hstack(&[dog.subcols(40, 40), cat.subcols(40, 40)]);
    let labels: Vec<usize> = (0..80).map(|j| usize::from(j >= 40)).collect();
    let t = one_hot(&labels, 2);
    let scaler = MinMaxScaler::fit(x.as_ref());
    let (xs, x2s) = (scaler.transform(x.as_ref()), scaler.transform(x2.as_ref()));

    let mut rng = Rng::seed_from_u64(seed);
    let mut net = Sequential::new()
        .with(Dense::new(1024, 2, Activation::Tanh, &mut rng))
        .with(Dense::new(2, 2, Activation::Softmax, &mut rng));

    // MATLAB's dividerand: a random 15% of the training images for validation.
    let perm = rng.permutation(80);
    let (val_idx, fit_idx) = if all_data {
        (&perm[..0], &perm[..])
    } else {
        perm.split_at(12)
    };
    let (xf, tf) = (
        select_columns(xs.as_ref(), fit_idx),
        select_columns(t.as_ref(), fit_idx),
    );
    let (xv, tv) = (
        select_columns(xs.as_ref(), val_idx),
        select_columns(t.as_ref(), val_idx),
    );
    let (mut train_curve, mut val_curve) = (Vec::new(), Vec::new());
    let mut best = (f64::INFINITY, net.params(), 0);
    let opts = LbfgsOptions {
        max_iter: 200,
        gtol: 1e-6,
        ..LbfgsOptions::default()
    };
    let w0 = net.params();
    let fit = lbfgs(
        |w, g| {
            net.set_params(w);
            let v = net.loss_and_grad(xf.as_ref(), tf.as_ref(), Loss::CrossEntropy);
            g.copy_from_slice(&net.gradient());
            train_curve.push(v);
            if !all_data {
                let vv = net.loss(xv.as_ref(), tv.as_ref(), Loss::CrossEntropy);
                val_curve.push(vv);
                if vv < best.0 {
                    best = (vv, w.to_vec(), val_curve.len());
                }
            }
            v
        },
        &w0,
        &opts,
    );
    println!(
        "L-BFGS: {} iterations, {} evaluations, training cross-entropy {:.3e}",
        fit.iterations, fit.evaluations, fit.f
    );
    if all_data {
        net.set_params(&fit.x);
    } else {
        println!(
            "keeping evaluation {} with the lowest validation cross-entropy, {:.3e}",
            best.2, best.0
        );
        net.set_params(&best.1);
    }

    let y = net.predict(xs.as_ref());
    let y2 = net.predict(x2s.as_ref());
    let acc = accuracy(&argmax_columns(y.as_ref()), &labels);
    let acc2 = accuracy(&argmax_columns(y2.as_ref()), &labels);
    println!(
        "accuracy: training images {:.1}%, withheld images {:.1}% ({} of 80 wrong)",
        100.0 * acc,
        100.0 * acc2,
        ((1.0 - acc2) * 80.0).round()
    );

    let row =
        |m: &skeg_lab::Mat, i: usize| -> Vec<f64> { (0..m.ncols()).map(|j| m[(i, j)]).collect() };
    let path = figure_path("dog_cat_patternnet.png");
    Figure::new(4, 1)
        .panel_size(900, 220)
        .panel(bars(
            "training: y1 (dog), images 1-40 dogs, 41-80 cats",
            &row(&y, 0),
        ))
        .panel(bars("training: y2 (cat)", &row(&y, 1)))
        .panel(bars("withheld: y1 (dog)", &row(&y2, 0)))
        .panel(bars("withheld: y2 (cat)", &row(&y2, 1)))
        .save(&path)?;
    println!("Wrote {}", path.display());

    let k: Vec<f64> = (1..=train_curve.len()).map(|k| k as f64).collect();
    let mut perf = LinePlot::new()
        .title("Training performance (cf. Fig. 6.7)")
        .x_label("function evaluation")
        .y_label("cross-entropy")
        .log_y(true)
        .series(Series::line(&k, &train_curve).label("training").width(2));
    if !all_data {
        perf = perf.series(Series::line(&k, &val_curve).label("validation").width(2));
    }
    let path = figure_path("dog_cat_training.png");
    Figure::new(1, 1)
        .panel_size(700, 460)
        .panel(perf)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
