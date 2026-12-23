//! Section 5.6, linear and quadratic discriminant analysis (Codes 5.11–5.13,
//! Figs. 5.18–5.21).
//!
//! Features are the loadings on modes 2 and 4 (`v(:, 2:2:4)`); training uses dogs
//! 1–60 and cats 81–140, testing dogs 61–80 and cats 141–160.
//!
//! * `fig5_18_lda_projection.png`: the idea of Eq. 5.22. Histograms of the
//!   training data projected on a poor direction (perpendicular to Fisher's) and
//!   on Fisher's direction `S_W⁻¹(μ_dog − μ_cat)`, which separates the classes.
//! * `fig5_19_lda_labels.png`: the LDA labels of the 40 test images (+1 dog,
//!   −1 cat; the truth is 20 ones then 20 minus ones) and the data.
//! * `fig5_20_lda_crossval.png`: test accuracy over 100 random 60/20 splits
//!   per class, and its mean (dotted).
//! * `fig5_21_lda_qda.png`: the LDA line and the QDA curve separating dogs from
//!   cats.
//!
//! The fixed split reproduces the book exactly: 82.5% with the wavelet features
//! (2/20 cats and 5/20 dogs mislabeled) and, with the raw-image features, 9/20 cats
//! and 4/20 dogs. **Code 5.12 has two bugs**, copied by the notebook: the cats are
//! indexed `r2(1:60)+60`, i.e. rows 61–140, so 20 dogs are trained as cats (cats
//! are rows 81–160); and `E = sum(abs(class − truth))/40*100` counts each error
//! twice, because the labels are ±1. This example uses offset 80 and plots the
//! accuracy; both versions' mean errors are printed.

use ch05_classify::{
    BLACK, GREEN, MAGENTA, RED, col, contour_segments, dog_cat_split, dots, features, figure_path,
    load_dogs_cats, load_dogs_cats_wavelet, rng, seed_arg, select, with_contour,
};
use rand::seq::SliceRandom;
use skeg_lab::Mat;
use skeg_lab::classify::{Lda, Qda, accuracy, fisher_direction, signs_from_labels};
use skeg_lab::core::grid::arange;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Series};

/// Histogram counts of `values` over `nbins` equal bins spanning `[lo, hi]`.
fn hist(values: &[f64], lo: f64, hi: f64, nbins: usize) -> (Vec<f64>, Vec<f64>) {
    let w = (hi - lo) / nbins as f64;
    let mut counts = vec![0.0; nbins];
    for &v in values {
        let k = (((v - lo) / w).floor().max(0.0) as usize).min(nbins - 1);
        counts[k] += 1.0;
    }
    let centres = (0..nbins).map(|k| lo + (k as f64 + 0.5) * w).collect();
    (centres, counts)
}

fn main() -> anyhow::Result<()> {
    let mut r = rng(seed_arg(1)?);
    let wave = features(load_dogs_cats_wavelet()?.as_ref())?;
    let raw = features(load_dogs_cats()?.as_ref())?;
    let v = wave.v.as_ref();

    // Code 5.11, wavelet and raw features.
    let (xtrain, label, test, truth) = dog_cat_split(v, &[1, 3]);
    let lda = Lda::fit(xtrain.as_ref(), &label)?;
    let pred = lda.predict(test.as_ref())?;
    for (name, svd) in [("wavelet", &wave), ("raw", &raw)] {
        let (xt, lt, te, tr) = dog_cat_split(svd.v.as_ref(), &[1, 3]);
        let p = Lda::fit(xt.as_ref(), &lt)?.predict(te.as_ref())?;
        let dogs = p[..20].iter().filter(|&&c| c != 1).count();
        let cats = p[20..].iter().filter(|&&c| c != 0).count();
        println!(
            "LDA ({name} images): {:.1}% correct, {cats}/20 cats and {dogs}/20 dogs mislabeled",
            100.0 * accuracy(&tr, &p)
        );
    }

    // Fig. 5.18: projections on a poor direction and on Fisher's.
    let w = fisher_direction(xtrain.as_ref(), &label)?;
    let mut fig = Figure::new(1, 2).panel_size(520, 380);
    for (dir, title) in [
        ([-w[1], w[0]], "(a) poor projection"),
        ([w[0], w[1]], "(b) Fisher (LDA) projection"),
    ] {
        let proj: Vec<f64> = (0..xtrain.nrows())
            .map(|i| dir[0] * xtrain[(i, 0)] + dir[1] * xtrain[(i, 1)])
            .collect();
        let lo = proj.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = proj.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let dogs: Vec<f64> = (0..120)
            .filter(|&i| label[i] == 1)
            .map(|i| proj[i])
            .collect();
        let cats: Vec<f64> = (0..120)
            .filter(|&i| label[i] == 0)
            .map(|i| proj[i])
            .collect();
        let (cx, hd) = hist(&dogs, lo, hi, 15);
        let (_, hc) = hist(&cats, lo, hi, 15);
        fig = fig.panel(
            LinePlot::new()
                .title(title)
                .x_label("projection w·x")
                .series(Series::line(&cx, &hd).color(GREEN).label("dogs"))
                .series(Series::line(&cx, &hc).color(MAGENTA).label("cats")),
        );
    }
    let path = figure_path("fig5_18_lda_projection.png");
    fig.save(&path)?;
    println!("wrote {}", path.display());

    // Fig. 5.19.
    let signs: Vec<f64> = signs_from_labels(&pred)
        .iter()
        .map(|&s| f64::from(s))
        .collect();
    let idx: Vec<f64> = (1..=40).map(f64::from).collect();
    let scatter = || {
        LinePlot::new()
            .x_label("v2")
            .y_label("v4")
            .series(dots(&col(v, 1)[..80], &col(v, 3)[..80], GREEN, 4).label("dogs"))
            .series(dots(&col(v, 1)[80..], &col(v, 3)[80..], MAGENTA, 4).label("cats"))
    };
    let path = figure_path("fig5_19_lda_labels.png");
    Figure::new(2, 1)
        .panel_size(700, 330)
        .panel(
            LinePlot::new()
                .title(format!(
                    "LDA test labels: {:.1}% correct",
                    100.0 * accuracy(&truth, &pred)
                ))
                .x_label("test image (1–20 dogs, 21–40 cats)")
                .series(Series::bars(&idx, &signs).color(RGBColor(90, 90, 90))),
        )
        .panel(scatter().title("wavelet modes 2 and 4"))
        .save(&path)?;
    println!("wrote {}", path.display());

    // Code 5.12: 100 random splits, corrected (offset 80) and as printed (offset 60).
    let mut acc = Vec::new();
    for (offset, name) in [(80, "corrected"), (60, "as printed in Code 5.12")] {
        let mut errs = Vec::new();
        for _ in 0..100 {
            let mut r1: Vec<usize> = (0..80).collect();
            let mut r2: Vec<usize> = (0..80).collect();
            r1.shuffle(&mut r);
            r2.shuffle(&mut r);
            let tr: Vec<usize> = r1[..60]
                .iter()
                .copied()
                .chain(r2[..60].iter().map(|i| i + offset))
                .collect();
            let te: Vec<usize> = r1[60..]
                .iter()
                .copied()
                .chain(r2[60..].iter().map(|i| i + offset))
                .collect();
            let lab: Vec<usize> = (0..120).map(|i| usize::from(i < 60)).collect();
            let tl: Vec<usize> = (0..40).map(|i| usize::from(i < 20)).collect();
            let p = Lda::fit(select(v, &tr, &[1, 3]).as_ref(), &lab)?
                .predict(select(v, &te, &[1, 3]).as_ref())?;
            let a = accuracy(&tl, &p);
            errs.push(1.0 - a);
            if offset == 80 {
                acc.push(100.0 * a);
            }
        }
        let mean = 100.0 * errs.iter().sum::<f64>() / 100.0;
        println!(
            "cross-validation ({name}): mean error {mean:.1}% (Code 5.12's formula would report {:.1}%)",
            2.0 * mean
        );
    }
    let mean_acc = acc.iter().sum::<f64>() / acc.len() as f64;
    let trials: Vec<f64> = (1..=100).map(f64::from).collect();
    let path = figure_path("fig5_20_lda_crossval.png");
    Figure::new(1, 1)
        .panel_size(800, 400)
        .panel(
            LinePlot::new()
                .title(format!(
                    "LDA accuracy over 100 random splits (mean {mean_acc:.1}%)"
                ))
                .x_label("trial")
                .y_label("accuracy (%)")
                .series(Series::bars(&trials, &acc).color(RGBColor(128, 128, 128)))
                .series(
                    Series::line(&[0.5, 100.5], &[mean_acc, mean_acc])
                        .color(RED)
                        .dashed(),
                ),
        )
        .save(&path)?;
    println!("wrote {}", path.display());

    // Code 5.13: LDA line and QDA curve.
    let (wl, b) = lda.boundary()?;
    let xs = arange(-0.15, 0.25, 0.005);
    let line_y: Vec<f64> = xs.iter().map(|x| -(wl[0] * x + b) / wl[1]).collect();
    let qda = Qda::fit(xtrain.as_ref(), &label)?;
    let qp = qda.predict(test.as_ref())?;
    println!(
        "QDA: {:.1}% correct on the test images",
        100.0 * accuracy(&truth, &qp)
    );
    let ys = arange(-0.3, 0.25, 0.005);
    let grid = Mat::from_fn(xs.len() * ys.len(), 2, |k, c| {
        if c == 0 {
            xs[k % xs.len()]
        } else {
            ys[k / xs.len()]
        }
    });
    let s = qda.scores(grid.as_ref())?;
    let diff = Mat::from_fn(ys.len(), xs.len(), |i, j| {
        let k = i * xs.len() + j;
        s[(k, 1)] - s[(k, 0)]
    });
    let segs = contour_segments(&xs, &ys, diff.as_ref(), 0.0);
    let (lx, ly) = ch05_classify::clip(&xs, &line_y, (-0.15, 0.25), (-0.3, 0.25));
    let path = figure_path("fig5_21_lda_qda.png");
    Figure::new(1, 2)
        .panel_size(520, 460)
        .panel(
            scatter()
                .title("(a) linear discriminant")
                .x_range(-0.15, 0.25)
                .y_range(-0.3, 0.25)
                .series(Series::line(&lx, &ly).color(BLACK).width(2)),
        )
        .panel(with_contour(
            scatter()
                .title("(b) quadratic discriminant")
                .x_range(-0.15, 0.25)
                .y_range(-0.3, 0.25),
            &segs,
            BLACK,
        ))
        .save(&path)?;
    println!("wrote {}", path.display());
    Ok(())
}
