//! Section 5.3, k-means clustering (Codes 5.5–5.7, Figs. 5.10–5.11).
//!
//! Two Gaussian ellipses (Code 5.5): `(x, y)` at the origin (red) and `(x3, y3)`,
//! centred at (1, −2) and rotated by π/4 (blue), 150 points each; the first 100
//! of each train, the last 50 test.
//!
//! * `fig5_10_lloyd.png`: four iterations of Lloyd's algorithm from the guesses
//!   (−1, 0) and (1, 0) (Code 5.6). Each panel shows the labels assigned by the
//!   current means (stars), which are then moved to the cluster centroids.
//! * `fig5_11_kmeans.png`: k-means with k-means++ seeding (`kmeans(Y, 2)`, Code 5.7)
//!   and the decision line halfway between the two centers, perpendicular to the
//!   line joining them, over the training data (top) and the test data (bottom).
//!
//! Lloyd's algorithm converges from the book's guesses to the same centers as
//! `kmeans`; the decision line is "clearly not optimal" because k-means knows
//! nothing about the elongated shapes. The data are seeded draws, so the
//! misclassification counts differ from the book's (one of 50 magenta and six of
//! 50 green test points).

use ch05_classify::{BLACK, BLUE, RED, clip, dots, figure_path, rng, seed_arg, two_ellipses, xy};
use skeg_lab::Mat;
use skeg_lab::classify::{KMeans, KMeansOptions};
use skeg_lab::core::linalg::vstack;
use skeg_lab::plot::{Figure, LinePlot, Series};

/// Index of the nearest row of `centers` to `(px, py)`.
fn nearest(centers: &Mat, px: f64, py: f64) -> usize {
    let d = |c: usize| (centers[(c, 0)] - px).powi(2) + (centers[(c, 1)] - py).powi(2);
    usize::from(d(1) < d(0))
}

fn main() -> anyhow::Result<()> {
    let mut r = rng(seed_arg(9)?);
    let (n1, n2) = (100, 50);
    let (x, y, x3, y3) = two_ellipses(&mut r, n1 + n2);
    let x1 = xy(&x3[..n1], &y3[..n1]);
    let x2 = xy(&x[..n1], &y[..n1]);
    let train = vstack(&[x1.as_ref(), x2.as_ref()]);

    // Code 5.6: Lloyd from the book's guesses, four updates.
    let init = Mat::from_fn(2, 2, |i, j| if j == 0 { [-1.0, 1.0][i] } else { 0.0 });
    let opts = KMeansOptions {
        max_iter: 4,
        tol: 0.0,
        ..KMeansOptions::default()
    };
    let lloyd = KMeans::lloyd(train.as_ref(), init.as_ref(), &opts)?;
    let mut fig = Figure::new(2, 2).panel_size(450, 380);
    for (j, c) in lloyd.history.iter().take(4).enumerate() {
        let (mut a, mut b): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        for i in 0..train.nrows() {
            if nearest(c, train[(i, 0)], train[(i, 1)]) == 0 {
                a.push(i);
            } else {
                b.push(i);
            }
        }
        let pick = |idx: &[usize], k: usize| idx.iter().map(|&i| train[(i, k)]).collect::<Vec<_>>();
        println!(
            "iteration {}: means ({:.3}, {:.3}) and ({:.3}, {:.3})",
            j + 1,
            c[(0, 0)],
            c[(0, 1)],
            c[(1, 0)],
            c[(1, 1)]
        );
        fig = fig.panel(
            LinePlot::new()
                .title(format!("({}) iteration {}", ["a", "b", "c", "d"][j], j + 1))
                .series(dots(&pick(&a, 0), &pick(&a, 1), RED, 3))
                .series(dots(&pick(&b, 0), &pick(&b, 1), BLUE, 3))
                .series(dots(
                    &[c[(0, 0)], c[(1, 0)]],
                    &[c[(0, 1)], c[(1, 1)]],
                    BLACK,
                    9,
                )),
        );
    }
    let path = figure_path("fig5_10_lloyd.png");
    fig.save(&path)?;
    println!("wrote {}", path.display());

    // Code 5.7: k-means with k-means++ seeding and its decision line.
    let km = KMeans::fit(train.as_ref(), 2, &KMeansOptions::default(), &mut r)?;
    let c = &km.centers;
    let full = KMeans::lloyd(train.as_ref(), init.as_ref(), &KMeansOptions::default())?;
    let fc = &full.centers;
    println!(
        "kmeans (k-means++): centers ({:.4}, {:.4}) and ({:.4}, {:.4}) after {} iterations",
        c[(0, 0)],
        c[(0, 1)],
        c[(1, 0)],
        c[(1, 1)],
        km.n_iter
    );
    println!(
        "Lloyd from the book's guess, run to convergence: ({:.4}, {:.4}) and ({:.4}, {:.4}) \
         after {} iterations",
        fc[(0, 0)],
        fc[(0, 1)],
        fc[(1, 0)],
        fc[(1, 1)],
        full.n_iter
    );
    let (midx, midy) = (
        f64::midpoint(c[(0, 0)], c[(1, 0)]),
        f64::midpoint(c[(0, 1)], c[(1, 1)]),
    );
    let slope = (c[(1, 1)] - c[(0, 1)]) / (c[(1, 0)] - c[(0, 0)]);
    let b = midy + midx / slope;
    let xsep = skeg_lab::core::grid::arange(-1.0, 2.0, 0.1);
    let ysep: Vec<f64> = xsep.iter().map(|v| -v / slope + b).collect();

    // Which cluster is which ellipse: the one nearer each ellipse's training mean.
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let red_cluster = nearest(c, mean(&x[..n1]), mean(&y[..n1]));
    let errors = |xs: &[f64], ys: &[f64], cluster: usize| {
        xs.iter()
            .zip(ys)
            .filter(|&(&a, &b)| nearest(c, a, b) != cluster)
            .count()
    };
    println!(
        "test errors: {} of {n2} red and {} of {n2} blue points on the wrong side",
        errors(&x[n1..], &y[n1..], red_cluster),
        errors(&x3[n1..], &y3[n1..], 1 - red_cluster)
    );
    let (xr, yr) = ((-2.0, 4.0), (-3.0, 2.0));
    let (lx, ly) = clip(&xsep, &ysep, xr, yr);
    let panel = |title: &str, rng: std::ops::Range<usize>| {
        let (ax, ay) = clip(&x[rng.clone()], &y[rng.clone()], xr, yr);
        let (bx, by) = clip(&x3[rng.clone()], &y3[rng], xr, yr);
        LinePlot::new()
            .title(title)
            .x_range(xr.0, xr.1)
            .y_range(yr.0, yr.1)
            .series(dots(&ax, &ay, RED, 3))
            .series(dots(&bx, &by, BLUE, 3))
            .series(Series::line(&lx, &ly).color(BLACK).width(2))
    };
    let path = figure_path("fig5_11_kmeans.png");
    Figure::new(2, 1)
        .panel_size(600, 420)
        .panel(panel("(a) training data and k-means decision line", 0..n1))
        .panel(panel("(b) test data", n1..n1 + n2))
        .save(&path)?;
    println!("wrote {}", path.display());
    Ok(())
}
