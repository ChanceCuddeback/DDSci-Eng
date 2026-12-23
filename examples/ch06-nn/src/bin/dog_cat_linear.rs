//! Section 6.1 (Code 6.1, Figs. 6.3–6.4): a one-layer, linear "network" that
//! labels wavelet-transformed images as dog (`+1`) or cat (`−1`). The weights solve
//! `A X = Y` (Eq. 6.8) by least squares, `A = Y X⁺` (Eq. 6.9), and by the LASSO,
//! which picks a sparse set of pixels. Trained on 60 dogs and 60 cats, tested on the
//! next 20 of each.
//!
//! The book calls MATLAB's `lasso(train.', label.', 'Lambda', 0.1)`, which
//! standardizes the pixels and fits an intercept; that is what is plotted here
//! (`skeg_lab_sparse::lasso` with `standardize`). The notebook calls scikit-learn's
//! `Lasso()` instead: `alpha = 1` on the raw pixels. Its result is printed as well,
//! and checked against scikit-learn in `tests/compare_python.rs`.
//!
//! Fig. 6.4 shows `flipud(reshape(A, 32, 32))` with `pcolor`, which draws the first
//! row at the bottom; the image here is `reshape(A, 32, 32)` drawn top-down, the same
//! picture.
//!
//! Run: `cargo run -p ch06-nn --bin dog_cat_linear`

use ch06_nn::{figure_path, image, load_dog_cat};
use skeg_lab::Mat;
use skeg_lab::core::linalg::{hstack, pinv};
use skeg_lab::plot::{Figure, ImagePlot, LinePlot, PALETTE, Series};
use skeg_lab::sparse::{LassoOptions, lasso};

/// `sign(scores)`, accuracy, and dogs/cats misclassified (first 20 are dogs).
fn evaluate(scores: &[f64]) -> (Vec<f64>, f64, usize, usize) {
    let labels: Vec<f64> = scores.iter().map(|s| s.signum()).collect();
    let dog_miss = labels[..20].iter().filter(|&&l| l < 0.0).count();
    let cat_miss = labels[20..].iter().filter(|&&l| l > 0.0).count();
    let acc = 1.0 - (dog_miss + cat_miss) as f64 / 40.0;
    (labels, acc, dog_miss, cat_miss)
}

fn bars(title: &str, y: &[f64]) -> LinePlot {
    let x: Vec<f64> = (1..=y.len()).map(|k| k as f64).collect();
    LinePlot::new()
        .title(title)
        .series(Series::bars(&x, y).color(PALETTE[0]))
}

fn main() -> anyhow::Result<()> {
    let (dog, cat) = load_dog_cat()?;
    let train = hstack(&[dog.subcols(0, 60), cat.subcols(0, 60)]);
    let test = hstack(&[dog.subcols(60, 20), cat.subcols(60, 20)]);
    let label: Vec<f64> = (0..120).map(|j| if j < 60 { 1.0 } else { -1.0 }).collect();
    let y = Mat::from_fn(1, 120, |_, j| label[j]);

    // Least squares: A = Y X⁺.
    let a_pinv = &y * pinv(train.as_ref())?;
    let scores_pinv: Vec<f64> = (&a_pinv * &test).row(0).iter().copied().collect();
    let w_pinv: Vec<f64> = a_pinv.row(0).iter().copied().collect();
    let (lab_pinv, acc, dm, cm) = evaluate(&scores_pinv);
    println!(
        "pinv:  test accuracy {:.0}% ({dm} of 20 dogs, {cm} of 20 cats misclassified), \
         {} nonzero weights",
        100.0 * acc,
        w_pinv.iter().filter(|w| w.abs() > 0.0).count()
    );

    // LASSO as in the book (MATLAB: standardized pixels, intercept, λ = 0.1).
    let book = LassoOptions {
        standardize: true,
        ..LassoOptions::default()
    };
    let fit = lasso(train.transpose(), &label, 0.1, &book)?;
    let scores_lasso = fit.predict(test.transpose());
    let (lab_lasso, acc, dm, cm) = evaluate(&scores_lasso);
    let nnz = fit.coef.iter().filter(|w| w.abs() > 0.0).count();
    println!(
        "LASSO (book, λ = 0.1 standardized): test accuracy {:.0}% ({dm} dogs, {cm} cats \
         misclassified), {nnz} nonzero weights",
        100.0 * acc
    );
    // The notebook's scikit-learn call.
    let nb = lasso(train.transpose(), &label, 1.0, &LassoOptions::default())?;
    let (_, acc, dm, cm) = evaluate(&nb.predict(test.transpose()));
    println!(
        "LASSO (notebook, sklearn alpha = 1): test accuracy {:.0}% ({dm} dogs, {cm} cats \
         misclassified), {} nonzero weights",
        100.0 * acc,
        nb.coef.iter().filter(|w| w.abs() > 0.0).count()
    );

    let path = figure_path("dog_cat_linear.png");
    Figure::new(4, 1)
        .panel_size(900, 230)
        .panel(bars(
            "(a) pinv: labels of the 40 test images (dogs 1-20)",
            &lab_pinv,
        ))
        .panel(bars("(b) pinv: weights A (1024 pixels)", &w_pinv))
        .panel(bars("(c) LASSO: labels of the test images", &lab_lasso))
        .panel(bars("(d) LASSO: weights A", &fit.coef))
        .save(&path)?;
    println!("Wrote {}", path.display());

    let path = figure_path("dog_cat_weights.png");
    Figure::new(1, 2)
        .panel_size(420, 440)
        .panel(ImagePlot::new(image(&w_pinv, 32, 32)).title("A from pinv"))
        .panel(ImagePlot::new(image(&fit.coef, 32, 32)).title("A from LASSO"))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
