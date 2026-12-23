//! Section 5.7, support vector machines (Code 5.14, Figs. 5.22–5.23).
//!
//! * `fig5_22_svm_margin.png`: (a) the maximum-margin hyperplane `w·x + b = 0` of
//!   a linear SVM (Eq. 5.31, large `C`), its margins `w·x + b = ±1` and the support
//!   vectors (circled); (b) another separating line, the perpendicular bisector of
//!   the class means, with its much thinner margin.
//! * `fig5_23_ring_embedding.png`: the rings of Fig. 5.8(b) lifted by
//!   `(x1, x2) → (x1, x2, x1² + x2²)` (Eq. 5.34). The plane `z3 = 14` separates
//!   them; at `z3 = 0` it is the circle of radius √14.
//! * `svm_kernels.png`: what the kernel trick buys: RBF-kernel SVMs separate the
//!   half moons and rings of Fig. 5.8 with curved boundaries (black).
//! * `svm_dogcat.png`: test labels of the dogs and cats from modes 2–21 (Code 5.14)
//!   for a linear and an RBF SVM.
//!
//! The RBF width differs between sources: MATLAB's `fitcsvm(..., 'RBF')` uses
//! `K = exp(−‖x − x'‖²)` (kernel scale 1), the notebook `gamma='auto'`, i.e.
//! `exp(−‖x − x'‖²/20)` for 20 features. Both are run. The cross-validated loss is
//! 10-fold stratified (scikit-learn's folds; `crossval` draws random folds), so it
//! is exactly comparable with the notebook's `cross_val_score`.

use ch05_classify::{
    BLACK, GREEN, MAGENTA, clip, contour_segments, dog_cat_split, dots, features, figure_path,
    load_dogs_cats_wavelet, randn, rng, seed_arg, with_contour, xy,
};
use skeg_lab::Mat;
use skeg_lab::classify::{
    Kernel, Svm, SvmOptions, accuracy, cross_val_accuracy, signs_from_labels,
};
use skeg_lab::core::grid::linspace;
use skeg_lab::core::linalg::vstack;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Plot3d, Series, Series3d};

/// Points of the line `w·x + b = level` across `x ∈ [lo, hi]`.
fn line(w: &[f64], b: f64, level: f64, lo: f64, hi: f64) -> (Vec<f64>, Vec<f64>) {
    let xs = linspace(lo, hi, 400);
    let ys = xs.iter().map(|x| (level - b - w[0] * x) / w[1]).collect();
    (xs, ys)
}

/// Decision-boundary segments of `svm` over a grid covering `xr × yr`.
fn boundary(svm: &Svm, xr: (f64, f64), yr: (f64, f64)) -> anyhow::Result<Vec<[(f64, f64); 2]>> {
    let xs = linspace(xr.0, xr.1, 120);
    let ys = linspace(yr.0, yr.1, 120);
    let grid = Mat::from_fn(xs.len() * ys.len(), 2, |k, c| {
        if c == 0 {
            xs[k % xs.len()]
        } else {
            ys[k / xs.len()]
        }
    });
    let f = svm.decision_function(grid.as_ref())?;
    let z = Mat::from_fn(ys.len(), xs.len(), |i, j| f[i * xs.len() + j]);
    Ok(contour_segments(&xs, &ys, z.as_ref(), 0.0))
}

fn main() -> anyhow::Result<()> {
    let mut r = rng(seed_arg(4)?);

    // Fig. 5.22: two separable clouds.
    let n = 30;
    let ax: Vec<f64> = randn(&mut r, n).iter().map(|v| 0.6 * v - 1.5).collect();
    let ay: Vec<f64> = randn(&mut r, n).iter().map(|v| 0.6 * v + 0.5).collect();
    let bx: Vec<f64> = randn(&mut r, n).iter().map(|v| 0.6 * v + 1.5).collect();
    let by: Vec<f64> = randn(&mut r, n).iter().map(|v| 0.6 * v - 0.5).collect();
    let x = vstack(&[xy(&ax, &ay).as_ref(), xy(&bx, &by).as_ref()]);
    let y: Vec<usize> = (0..2 * n).map(|i| usize::from(i >= n)).collect();
    let hard = SvmOptions {
        c: 1e4,
        tol: 1e-8,
        ..SvmOptions::default()
    };
    let svm = Svm::fit(x.as_ref(), &y, Kernel::Linear, &hard)?;
    let (w, b) = svm.hyperplane()?;
    let wn = w.iter().map(|v| v * v).sum::<f64>().sqrt();
    println!(
        "linear SVM: w = ({:.3}, {:.3}), b = {:.3}, margin 2/‖w‖ = {:.3}, {} support vectors, \
         training accuracy {:.3}",
        w[0],
        w[1],
        b,
        2.0 / wn,
        svm.support.len(),
        accuracy(&y, &svm.predict(x.as_ref())?)
    );
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    // Perpendicular bisector of the means, scaled so its closest point has |f| = 1.
    let (ma, mb) = ((mean(&ax), mean(&ay)), (mean(&bx), mean(&by)));
    let w2 = [mb.0 - ma.0, mb.1 - ma.1];
    let b2 = -(w2[0] * f64::midpoint(ma.0, mb.0) + w2[1] * f64::midpoint(ma.1, mb.1));
    let fmin = (0..2 * n)
        .map(|i| (w2[0] * x[(i, 0)] + w2[1] * x[(i, 1)] + b2).abs())
        .fold(f64::INFINITY, f64::min);
    let (w2, b2) = ([w2[0] / fmin, w2[1] / fmin], b2 / fmin);
    let errors2 = (0..2 * n)
        .filter(|&i| usize::from(w2[0] * x[(i, 0)] + w2[1] * x[(i, 1)] + b2 > 0.0) != y[i])
        .count();
    println!(
        "mean bisector: margin {:.3}, {errors2} training errors",
        2.0 / (w2[0] * w2[0] + w2[1] * w2[1]).sqrt()
    );
    let (xr, yr) = ((-3.5, 3.5), (-2.5, 2.5));
    let panel = |title: String, w: &[f64], b: f64, sv: &[usize]| {
        let mut p = LinePlot::new()
            .title(title)
            .x_range(xr.0, xr.1)
            .y_range(yr.0, yr.1)
            .series(dots(&ax, &ay, GREEN, 5))
            .series(dots(&bx, &by, MAGENTA, 5));
        for (level, dashed) in [(0.0, false), (1.0, true), (-1.0, true)] {
            let (lx, ly) = line(w, b, level, xr.0, xr.1);
            let (lx, ly) = clip(&lx, &ly, xr, yr);
            let s = Series::line(&lx, &ly).color(BLACK).width(2);
            p = p.series(if dashed { s.dashed() } else { s });
        }
        let svx: Vec<f64> = sv.iter().map(|&i| x[(i, 0)]).collect();
        let svy: Vec<f64> = sv.iter().map(|&i| x[(i, 1)]).collect();
        p.series(dots(&svx, &svy, BLACK, 8)).series(
            Series::points(&svx, &svy)
                .color(RGBColor(255, 255, 255))
                .width(4),
        )
    };
    let path = figure_path("fig5_22_svm_margin.png");
    Figure::new(1, 2)
        .panel_size(520, 420)
        .panel(panel(
            format!("(a) SVM: margin {:.2}", 2.0 / wn),
            &w,
            b,
            &svm.support,
        ))
        .panel(panel(
            format!(
                "(b) bisector of the means: margin {:.2}",
                2.0 / (w2[0] * w2[0] + w2[1] * w2[1]).sqrt()
            ),
            &w2,
            b2,
            &[],
        ))
        .save(&path)?;
    println!("wrote {}", path.display());

    // Fig. 5.23 and the kernel SVMs: rings and half moons of Fig. 5.8.
    let m = 300;
    let rad: Vec<f64> = randn(&mut r, m).iter().map(|v| 7.0 + v).collect();
    let th: Vec<f64> = randn(&mut r, m)
        .iter()
        .map(|v| std::f64::consts::TAU * v)
        .collect();
    let xr_: Vec<f64> = rad.iter().zip(&th).map(|(a, t)| a * t.cos()).collect();
    let yr_: Vec<f64> = rad.iter().zip(&th).map(|(a, t)| a * t.sin()).collect();
    let x5 = randn(&mut r, m);
    let y5 = randn(&mut r, m);
    let zr: Vec<f64> = xr_.iter().zip(&yr_).map(|(a, b)| a * a + b * b).collect();
    let z5: Vec<f64> = x5.iter().zip(&y5).map(|(a, b)| a * a + b * b).collect();
    let mut p3 = Plot3d::new()
        .title("rings lifted to z3 = x1² + x2², plane z3 = 14")
        .axis_labels("x1", "x2", "z3")
        .view(-2.35, 0.35)
        .series(Series3d::points(&xr_, &yr_, &zr).color(GREEN))
        .series(Series3d::points(&x5, &y5, &z5).color(MAGENTA));
    let g = linspace(-10.0, 10.0, 11);
    for &v in &g {
        p3 = p3
            .series(
                Series3d::line(&[v, v], &[-10.0, 10.0], &[14.0, 14.0])
                    .color(RGBColor(150, 150, 150)),
            )
            .series(
                Series3d::line(&[-10.0, 10.0], &[v, v], &[14.0, 14.0])
                    .color(RGBColor(150, 150, 150)),
            );
    }
    let t = linspace(0.0, std::f64::consts::TAU, 100);
    let cx: Vec<f64> = t.iter().map(|a| 14f64.sqrt() * a.cos()).collect();
    let cy: Vec<f64> = t.iter().map(|a| 14f64.sqrt() * a.sin()).collect();
    p3 = p3.series(
        Series3d::line(&cx, &cy, &vec![0.0; t.len()])
            .color(BLACK)
            .width(2),
    );
    let ring_errors =
        zr.iter().filter(|&&z| z < 14.0).count() + z5.iter().filter(|&&z| z >= 14.0).count();
    println!(
        "plane z3 = 14 misclassifies {ring_errors} of {} ring points",
        2 * m
    );
    let path = figure_path("fig5_23_ring_embedding.png");
    Figure::new(1, 1)
        .panel_size(800, 650)
        .panel(p3)
        .save(&path)?;
    println!("wrote {}", path.display());

    let mx1: Vec<f64> = randn(&mut r, m).iter().map(|v| 1.5 * v - 1.5).collect();
    let my1: Vec<f64> = randn(&mut r, m)
        .iter()
        .zip(&mx1)
        .map(|(e, x)| 1.2 * e + (x + 1.5).powi(2) - 7.0)
        .collect();
    let mx2: Vec<f64> = randn(&mut r, m).iter().map(|v| 1.5 * v + 1.5).collect();
    let my2: Vec<f64> = randn(&mut r, m)
        .iter()
        .zip(&mx2)
        .map(|(e, x)| 1.2 * e - (x - 1.5).powi(2) + 7.0)
        .collect();
    let mut fig = Figure::new(1, 2).panel_size(520, 480);
    for (title, (a, b), (c, d), xr, yr, gamma) in [
        (
            "half moons, RBF SVM",
            (&mx1, &my1),
            (&mx2, &my2),
            (-6.0, 6.0),
            (-12.0, 12.0),
            0.1,
        ),
        (
            "rings, RBF SVM",
            (&xr_, &yr_),
            (&x5, &y5),
            (-10.0, 10.0),
            (-10.0, 10.0),
            0.1,
        ),
    ] {
        let data = vstack(&[xy(a, b).as_ref(), xy(c, d).as_ref()]);
        let lab: Vec<usize> = (0..2 * m).map(|i| usize::from(i < m)).collect();
        let s = Svm::fit(
            data.as_ref(),
            &lab,
            Kernel::Rbf { gamma },
            &SvmOptions::default(),
        )?;
        let acc = accuracy(&lab, &s.predict(data.as_ref())?);
        println!(
            "{title}: training accuracy {acc:.3}, {} support vectors",
            s.support.len()
        );
        let (ga, gb) = clip(a, b, xr, yr);
        let (gc, gd) = clip(c, d, xr, yr);
        let p = LinePlot::new()
            .title(format!(
                "{title} (γ = {gamma}): {:.1}% correct",
                100.0 * acc
            ))
            .x_range(xr.0, xr.1)
            .y_range(yr.0, yr.1)
            .series(dots(&ga, &gb, GREEN, 3))
            .series(dots(&gc, &gd, MAGENTA, 3));
        fig = fig.panel(with_contour(p, &boundary(&s, xr, yr)?, BLACK));
    }
    let path = figure_path("svm_kernels.png");
    fig.save(&path)?;
    println!("wrote {}", path.display());

    // Code 5.14: dogs vs cats on wavelet modes 2–21.
    let svd = features(load_dogs_cats_wavelet()?.as_ref())?;
    let cols: Vec<usize> = (1..21).collect();
    let (xtrain, label, test, truth) = dog_cat_split(svd.v.as_ref(), &cols);
    let mut fig = Figure::new(3, 1).panel_size(700, 220);
    let idx: Vec<f64> = (1..=40).map(f64::from).collect();
    for (name, kernel) in [
        ("linear", Kernel::Linear),
        (
            "RBF, γ = 1/20 (notebook)",
            Kernel::Rbf { gamma: 1.0 / 20.0 },
        ),
        ("RBF, γ = 1 (MATLAB default)", Kernel::Rbf { gamma: 1.0 }),
    ] {
        let opts = SvmOptions::default();
        let model = Svm::fit(xtrain.as_ref(), &label, kernel, &opts)?;
        let pred = model.predict(test.as_ref())?;
        let cv = cross_val_accuracy(xtrain.as_ref(), &label, 10, |xt, yt, xe| {
            Svm::fit(xt, yt, kernel, &opts)?.predict(xe)
        })?;
        let loss = 1.0 - cv.iter().sum::<f64>() / cv.len() as f64;
        println!(
            "SVM ({name}): {} support vectors, test accuracy {:.3}, 10-fold loss {loss:.4}",
            model.support.len(),
            accuracy(&truth, &pred)
        );
        let s: Vec<f64> = signs_from_labels(&pred)
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        fig = fig.panel(
            LinePlot::new()
                .title(format!(
                    "{name}: test {:.1}% correct, 10-fold loss {loss:.3}",
                    100.0 * accuracy(&truth, &pred)
                ))
                .y_range(-1.2, 1.2)
                .series(Series::bars(&idx, &s).color(RGBColor(90, 90, 90))),
        );
    }
    let path = figure_path("svm_dogcat.png");
    fig.save(&path)?;
    println!("wrote {}", path.display());
    Ok(())
}
