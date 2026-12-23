//! Section 5.8, classification trees and random forests (Codes 5.15–5.17,
//! Figs. 5.24–5.27).
//!
//! * `fig5_24_iris_splits.png`: (a) petal length vs. petal width with the three
//!   splits of the iris tree (Fig. 5.25) as dotted lines; (b) sepal length vs.
//!   sepal width, where no axis-aligned split separates the species as well.
//! * Figs. 5.25 and 5.26 (the trees) are printed as text.
//! * `fig5_27_census_importance.png`: impurity-based importance of each variable
//!   for predicting salary > 50K from the 1994 census (full tree; the importances of
//!   a variable's one-hot columns are summed).
//! * `forest_dogcat.png`: 10-fold accuracy of random forests on the dog/cat
//!   features against the number of trees, next to a single tree.
//!
//! Book vs. this code:
//! * Iris (Code 5.15, `MaxNumSplits` 3): the same three splits, petal length
//!   < 2.45, petal width < 1.75, petal length < 4.95. The book prints 2.35 for the
//!   first, but setosa petals are at most 1.9 cm and versicolor at least 3.0, so the
//!   midpoint threshold is 2.45. The book's 10-fold class error is 4.67% with random
//!   folds; here the folds are scikit-learn's stratified ones.
//! * The first split ties: petal length < 2.45 and petal width < 0.8 both isolate the
//!   setosa. This crate takes the lowest feature index (petal length, as MATLAB);
//!   scikit-learn picks one at random.
//! * Dogs vs. cats (Code 5.16, `MaxNumSplits` 2): first split on mode 2 at 0.049,
//!   then mode 4, as in Fig. 5.26 (whose thresholds are 0.0490 and 0.0199).
//! * Census (Code 5.17): MATLAB uses the curvature test with surrogate splits,
//!   which is not reproduced; this is the plain CART importance. The notebook's
//!   bar labels are misassigned (see `py/ch05_classify_reference.py`).
//! * The random forest goes beyond the book, which only describes it.

use ch05_classify::{
    BLACK, GREEN, MAGENTA, ORANGE, dog_cat_split, dots, features, figure_path, iris_species,
    load_census, load_dogs_cats_wavelet, load_iris, rng, seed_arg,
};
use skeg_lab::MatRef;
use skeg_lab::classify::{DecisionTree, RandomForest, TreeOptions, cross_val_accuracy};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Series};

/// 10-fold cross-validated error of a tree with options `opts`.
fn cv_error(x: MatRef<'_>, y: &[usize], opts: &TreeOptions) -> anyhow::Result<f64> {
    let acc = cross_val_accuracy(x, y, 10, |xt, yt, xe| {
        DecisionTree::fit(xt, yt, opts)?.predict(xe)
    })?;
    Ok(1.0 - acc.iter().sum::<f64>() / acc.len() as f64)
}

fn main() -> anyhow::Result<()> {
    let mut r = rng(seed_arg(1)?);

    // Code 5.15: iris.
    let meas = load_iris()?;
    let species = iris_species();
    let names = ["sepal length", "sepal width", "petal length", "petal width"];
    let classes = ["setosa", "versicolor", "virginica"];
    let book = TreeOptions {
        max_splits: Some(3),
        ..TreeOptions::default()
    };
    let notebook = TreeOptions {
        max_depth: Some(3),
        ..TreeOptions::default()
    };
    let tree = DecisionTree::fit(meas.as_ref(), &species, &book)?;
    println!(
        "Fig. 5.25, iris tree with 3 splits:\n{}",
        tree.to_text(&names, &classes)
    );
    println!(
        "iris 10-fold class error: {:.4} (3 splits, book 0.0467), {:.4} (depth 3, notebook)",
        cv_error(meas.as_ref(), &species, &book)?,
        cv_error(meas.as_ref(), &species, &notebook)?
    );
    let setosa_max = (0..50)
        .map(|i| meas[(i, 2)])
        .fold(f64::NEG_INFINITY, f64::max);
    let versi_min = (50..100)
        .map(|i| meas[(i, 2)])
        .fold(f64::INFINITY, f64::min);
    println!("petal length: setosa max {setosa_max}, versicolor min {versi_min}");

    // Fig. 5.24: the splits.
    let thr: Vec<(usize, f64)> = tree
        .nodes
        .iter()
        .filter(|n| n.children.is_some())
        .map(|n| (n.feature, n.threshold))
        .collect();
    let colors = [GREEN, MAGENTA, ORANGE];
    let scatter = |a: usize, b: usize, title: &str| {
        let mut p = LinePlot::new()
            .title(title)
            .x_label(names[a])
            .y_label(names[b]);
        for (c, &color) in colors.iter().enumerate() {
            let rows = 50 * c..50 * (c + 1);
            let xs: Vec<f64> = rows.clone().map(|i| meas[(i, a)]).collect();
            let ys: Vec<f64> = rows.map(|i| meas[(i, b)]).collect();
            p = p.series(dots(&xs, &ys, color, 5).label(classes[c]));
        }
        p
    };
    let mut pa = scatter(2, 3, "(a) petal length / width with the tree's splits")
        .x_range(0.0, 7.0)
        .y_range(0.0, 3.0);
    // Split 1 (petal length) spans the plot; split 2 (petal width) the right part;
    // split 3 (petal length) below split 2.
    if let [(2, t1), (3, t2), (2, t3)] = thr[..] {
        pa = pa
            .series(Series::line(&[t1, t1], &[0.0, 3.0]).color(BLACK).dashed())
            .series(Series::line(&[t1, 7.0], &[t2, t2]).color(BLACK).dashed())
            .series(Series::line(&[t3, t3], &[0.0, t2]).color(BLACK).dashed());
    }
    let pb = scatter(0, 1, "(b) sepal length / width")
        .x_range(4.0, 8.0)
        .y_range(2.0, 4.5);
    let path = figure_path("fig5_24_iris_splits.png");
    Figure::new(1, 2)
        .panel_size(560, 460)
        .panel(pa)
        .panel(pb)
        .save(&path)?;
    println!("wrote {}", path.display());

    // Code 5.16: dogs vs. cats on wavelet modes 2–21.
    let svd = features(load_dogs_cats_wavelet()?.as_ref())?;
    let cols: Vec<usize> = (1..21).collect();
    let (xtrain, label, test, truth) = dog_cat_split(svd.v.as_ref(), &cols);
    let feat: Vec<String> = (2..22).map(|k| format!("x{k}")).collect();
    let feat: Vec<&str> = feat.iter().map(String::as_str).collect();
    let two = TreeOptions {
        max_splits: Some(2),
        ..TreeOptions::default()
    };
    let dc = DecisionTree::fit(xtrain.as_ref(), &label, &two)?;
    println!(
        "Fig. 5.26, dog/cat tree with 2 splits (x_k = mode k):\n{}",
        dc.to_text(&feat, &["cat (-1)", "dog (1)"])
    );
    let depth2 = TreeOptions {
        max_depth: Some(2),
        ..TreeOptions::default()
    };
    let single_err = cv_error(xtrain.as_ref(), &label, &two)?;
    println!(
        "dog/cat 10-fold class error: {single_err:.4} (2 splits, book ≈ 0.16), {:.4} (depth 2, notebook); \
         test accuracy {:.3}",
        cv_error(xtrain.as_ref(), &label, &depth2)?,
        skeg_lab::classify::accuracy(&truth, &dc.predict(test.as_ref())?)
    );

    // Random forests on the same data.
    let counts = [1usize, 5, 10, 25, 50, 100, 200, 500];
    let mut accs = Vec::new();
    for &m in &counts {
        let acc = cross_val_accuracy(xtrain.as_ref(), &label, 10, |xt, yt, xe| {
            RandomForest::fit(xt, yt, m, &TreeOptions::default(), &mut r)?.predict(xe)
        })?;
        let a = acc.iter().sum::<f64>() / acc.len() as f64;
        println!("random forest, {m:>3} trees: 10-fold accuracy {a:.4}");
        accs.push(a);
    }
    let full = cv_error(xtrain.as_ref(), &label, &TreeOptions::default())?;
    let xs: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
    let path = figure_path("forest_dogcat.png");
    Figure::new(1, 1)
        .panel_size(750, 420)
        .panel(
            LinePlot::new()
                .title("dogs vs cats, 10-fold accuracy")
                .x_label("number of trees")
                .log_x(true)
                .y_range(0.6, 1.0)
                .series(
                    Series::line(&xs, &accs)
                        .color(RGBColor(31, 119, 180))
                        .label("random forest"),
                )
                .series(
                    Series::line(&[1.0, 500.0], &[1.0 - single_err; 2])
                        .color(BLACK)
                        .dashed()
                        .label("tree, 2 splits"),
                )
                .series(
                    Series::line(&[1.0, 500.0], &[1.0 - full; 2])
                        .color(ORANGE)
                        .dashed()
                        .label("full tree"),
                ),
        )
        .save(&path)?;
    println!("wrote {}", path.display());

    // Code 5.17: census.
    let census = load_census()?;
    println!(
        "census: {} people, {} one-hot columns, {:.1}% earn > 50K",
        census.x.nrows(),
        census.x.ncols(),
        100.0 * census.y.iter().sum::<usize>() as f64 / census.y.len() as f64
    );
    let t = DecisionTree::fit(census.x.as_ref(), &census.y, &TreeOptions::default())?;
    let imp = t.feature_importances();
    let per_var: Vec<f64> = census
        .variables
        .iter()
        .map(|(_, c)| c.iter().map(|&j| imp[j]).sum())
        .collect();
    println!("full tree: {} splits, depth {}", t.n_splits(), t.depth());
    for ((name, _), v) in census.variables.iter().zip(&per_var) {
        println!("  {name:>15}: {v:.4}");
    }
    let pos: Vec<f64> = (1..=per_var.len()).map(|k| k as f64).collect();
    let legend: Vec<String> = census
        .variables
        .iter()
        .enumerate()
        .map(|(k, (n, _))| format!("{} {n}", k + 1))
        .collect();
    let path = figure_path("fig5_27_census_importance.png");
    Figure::new(1, 1)
        .panel_size(900, 450)
        .panel(
            LinePlot::new()
                .title("predictor importance for salary > 50K (CART, Gini)")
                .x_label(legend.join(", "))
                .series(Series::bars(&pos, &per_var).color(RGBColor(150, 150, 150))),
        )
        .save(&path)?;
    println!("wrote {}", path.display());
    Ok(())
}
