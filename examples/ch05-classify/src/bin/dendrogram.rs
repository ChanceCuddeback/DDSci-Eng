//! Section 5.4, hierarchical clustering and dendrograms (Codes 5.8–5.9,
//! Figs. 5.12–5.16).
//!
//! The data are the first 50 training points of each ellipse of Code 5.5: the
//! rotated ellipse (green, points 1–50) and the one at the origin (magenta, 51–100).
//!
//! * `fig5_12_data.png`: the 100 points.
//! * `fig5_13_four_points.png`: the agglomerative idea on four points: merge the
//!   closest pair into a point midway between them, repeat (median linkage, which
//!   is exactly this rule), and the resulting dendrogram.
//! * `fig5_14_dendrogram.png`: average-linkage dendrogram (`linkage(pdist(Y3),
//!   'average')`), colored below `0.85 · max(Z(:,3))`.
//! * `fig5_15_leaf_order.png`: the leaf order `O` as bars (Code 5.9). Perfect
//!   clustering puts points 1–50 on one side of the vertical line and 51–100 on the
//!   other.
//! * `fig5_16_dendrogram_fine.png`: the same tree colored below `0.25 · max`.
//!
//! The layout and colors are SciPy's (`dendrogram(Z, color_threshold=...)`), as in
//! the notebook; MATLAB's `dendrogram` may order the leaves differently. The data
//! are seeded draws, so the counts differ from the book's (two green and two
//! magenta points misplaced).

use ch05_classify::{
    BLACK, GREEN, MAGENTA, RED, dendrogram_plot, dots, figure_path, rng, seed_arg, two_ellipses, xy,
};
use skeg_lab::Mat;
use skeg_lab::classify::{Dendrogram, Linkage, Metric, fcluster_distance, linkage, pdist};
use skeg_lab::core::linalg::vstack;
use skeg_lab::plot::{Figure, LinePlot, Series};

fn main() -> anyhow::Result<()> {
    let mut r = rng(seed_arg(9)?);
    let (x, y, x3, y3) = two_ellipses(&mut r, 150);
    let y3m = vstack(&[
        xy(&x3[..50], &y3[..50]).as_ref(),
        xy(&x[..50], &y[..50]).as_ref(),
    ]);

    let path = figure_path("fig5_12_data.png");
    Figure::new(1, 1)
        .panel_size(700, 450)
        .panel(
            LinePlot::new()
                .title("two Gaussian clusters, 50 points each")
                .series(dots(&x3[..50], &y3[..50], GREEN, 5))
                .series(dots(&x[..50], &y[..50], MAGENTA, 5)),
        )
        .save(&path)?;
    println!("wrote {}", path.display());

    // Fig. 5.13: four points, merged pairwise at their midpoints.
    let pts = Mat::from_fn(4, 2, |i, j| {
        [[0.0, 0.0], [2.0, 1.6], [2.6, 1.2], [4.5, -0.2]][i][j]
    });
    let z4 = linkage(&pdist(pts.as_ref(), Metric::Euclidean)?, Linkage::Median)?;
    let mut merged: Vec<(f64, f64)> = (0..4).map(|i| (pts[(i, 0)], pts[(i, 1)])).collect();
    let mut scatter = LinePlot::new()
        .title("merge the closest pair at its midpoint")
        .series(dots(
            &pts.col(0).iter().copied().collect::<Vec<_>>(),
            &pts.col(1).iter().copied().collect::<Vec<_>>(),
            BLACK,
            6,
        ));
    for t in 0..3 {
        let (a, b) = (z4[(t, 0)] as usize, z4[(t, 1)] as usize);
        let (pa, pb) = (merged[a], merged[b]);
        let mid = (f64::midpoint(pa.0, pb.0), f64::midpoint(pa.1, pb.1));
        println!(
            "merge {a} and {b} at distance {:.3} -> point {} at ({:.2}, {:.2})",
            z4[(t, 2)],
            4 + t,
            mid.0,
            mid.1
        );
        scatter = scatter
            .series(
                Series::line(&[pa.0, pb.0], &[pa.1, pb.1])
                    .color(RED)
                    .dashed(),
            )
            .series(dots(&[mid.0], &[mid.1], RED, 4));
        merged.push(mid);
    }
    let dn4 = Dendrogram::new(z4.as_ref(), 0.0)?;
    let path = figure_path("fig5_13_four_points.png");
    Figure::new(1, 2)
        .panel_size(450, 380)
        .panel(scatter)
        .panel(
            dendrogram_plot(&dn4).title(format!("dendrogram, leaves {:?} (0-based)", dn4.leaves)),
        )
        .save(&path)?;
    println!("wrote {}", path.display());

    // Code 5.8: average linkage and dendrogram.
    let z = linkage(&pdist(y3m.as_ref(), Metric::Euclidean)?, Linkage::Average)?;
    let zmax = (0..z.nrows()).map(|t| z[(t, 2)]).fold(0.0, f64::max);
    for (frac, name, fig) in [
        (0.85, "fig5_14_dendrogram.png", "5.14"),
        (0.25, "fig5_16_dendrogram_fine.png", "5.16"),
    ] {
        let dn = Dendrogram::new(z.as_ref(), frac * zmax)?;
        let flat = fcluster_distance(z.as_ref(), frac * zmax)?;
        let k = flat.iter().max().map_or(0, |m| m + 1);
        println!(
            "Fig. {fig}: threshold {frac} · max = {:.3}: {k} clusters ({} colored groups)",
            frac * zmax,
            dn.n_color_groups()
        );
        let path = figure_path(name);
        Figure::new(1, 1)
            .panel_size(1100, 450)
            .panel(dendrogram_plot(&dn).title(format!(
                "average linkage, colored below {frac} · max distance: {k} clusters"
            )))
            .save(&path)?;
        println!("wrote {}", path.display());
        if frac > 0.5 {
            // Code 5.9: leaf order.
            let leaves: Vec<f64> = dn.leaves.iter().map(|&l| l as f64 + 1.0).collect();
            // Either cluster may come first; each misplaced green displaces a magenta.
            let left_green = dn.leaves[..50].iter().filter(|&&l| l < 50).count();
            let wrong = left_green.min(50 - left_green);
            println!("leaf order: {wrong} green and {wrong} magenta points on the wrong side");
            let pos: Vec<f64> = (1..=100).map(f64::from).collect();
            let path = figure_path("fig5_15_leaf_order.png");
            Figure::new(1, 1)
                .panel_size(800, 500)
                .panel(
                    LinePlot::new()
                        .title("dendrogram leaf order (1-based observation index)")
                        .x_label("leaf position")
                        .series(Series::bars(&pos, &leaves).color(RGB_BAR))
                        .series(
                            Series::line(&[0.0, 100.0], &[50.0, 50.0])
                                .color(RED)
                                .dashed(),
                        )
                        .series(
                            Series::line(&[50.5, 50.5], &[0.0, 100.0])
                                .color(RED)
                                .dashed(),
                        ),
                )
                .save(&path)?;
            println!("wrote {}", path.display());
        }
    }
    Ok(())
}

const RGB_BAR: skeg_lab::plot::plotters::style::RGBColor =
    skeg_lab::plot::plotters::style::RGBColor(31, 119, 180);
