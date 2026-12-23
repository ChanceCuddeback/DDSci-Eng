//! Section 5.5, Gaussian mixture models and EM (Code 5.10, Fig. 5.17).
//!
//! The data are the loadings of the 160 wavelet images on modes 2 and 4
//! (`dogcat = v(:, 2:2:4)`), which separate dogs from cats best (Fig. 5.5).
//!
//! * `fig5_17_gmm.png`: (a) the data with contours of the fitted two-component
//!   density at levels 3, 7, …, 31 (the notebook's levels), (b) the density as a
//!   wireframe.
//! * `gmm_aic_diag.png`: the notebook's extra: diagonal-covariance mixtures with
//!   1–4 components and their AIC (lower is better).
//!
//! EM starts from a seeded k-means++ clustering (as `fitgmdist`'s default
//! `'plus'` start does). With the default seed it reaches nearly the book's
//! solution: proportions 0.370/0.630, means (−0.0277, −0.0728) and (0.0775, 0.0082),
//! AIC −792.65. The book reports 0.3555/0.6445, (−0.0290, −0.0753),
//! (0.0758, 0.0076) and AIC −792.81. scikit-learn started from the true dog/cat
//! split reaches a different local maximum: 0.450/0.550, AIC −789.7
//! (`py/ch05_classify_reference.py`; the Rust EM matches it to 1e-15 from the same
//! start). The likelihood has several local maxima for these 160 points. Mode signs follow
//! [`ch05_classify::orient_dogs_low`], so the picture may be mirrored relative to
//! the notebook's.

use ch05_classify::{
    BLACK, GREEN, MAGENTA, col, contour_segments, dots, features, figure_path,
    load_dogs_cats_wavelet, rng, seed_arg, select, wireframe, with_contour,
};
use skeg_lab::Mat;
use skeg_lab::classify::{CovarianceType, GaussianMixture, GmmOptions};
use skeg_lab::core::grid::{linspace, meshgrid};
use skeg_lab::plot::{Figure, LinePlot, Plot3d};

/// Density of `gmm` on the grid (`z[(i, j)]` at `(xs[j], ys[i])`).
fn density(gmm: &GaussianMixture, xs: &[f64], ys: &[f64]) -> anyhow::Result<Mat> {
    let (gx, gy) = meshgrid(xs, ys);
    let pts = Mat::from_fn(xs.len() * ys.len(), 2, |r, c| {
        let (i, j) = (r / xs.len(), r % xs.len());
        if c == 0 { gx[(i, j)] } else { gy[(i, j)] }
    });
    let lp = gmm.log_pdf(pts.as_ref())?;
    Ok(Mat::from_fn(ys.len(), xs.len(), |i, j| {
        lp[i * xs.len() + j].exp()
    }))
}

fn main() -> anyhow::Result<()> {
    let mut r = rng(seed_arg(1)?);
    let svd = features(load_dogs_cats_wavelet()?.as_ref())?;
    let all: Vec<usize> = (0..160).collect();
    let dogcat = select(svd.v.as_ref(), &all, &[1, 3]);

    let opts = GmmOptions::default();
    let gmm = GaussianMixture::fit(dogcat.as_ref(), 2, &opts, &mut r)?;
    for p in 0..2 {
        println!(
            "component {}: mixing proportion {:.6}, mean ({:.4}, {:.4})",
            p + 1,
            gmm.weights[p],
            gmm.means[(p, 0)],
            gmm.means[(p, 1)]
        );
    }
    println!(
        "AIC = {:.4} after {} EM iterations (converged: {})",
        gmm.aic(dogcat.as_ref())?,
        gmm.n_iter,
        gmm.converged
    );

    let xs = linspace(-0.15, 0.25, 50);
    let ys = linspace(-0.25, 0.2, 50);
    let z = density(&gmm, &xs, &ys)?;
    let v = svd.v.as_ref();
    let mut scatter = LinePlot::new()
        .title("(a) wavelet modes 2 and 4 with GMM contours")
        .x_label("v2")
        .y_label("v4")
        .x_range(-0.15, 0.25)
        .y_range(-0.25, 0.2)
        .series(dots(&col(v, 1)[..80], &col(v, 3)[..80], GREEN, 4).label("dogs"))
        .series(dots(&col(v, 1)[80..], &col(v, 3)[80..], MAGENTA, 4).label("cats"));
    for level in (3..32).step_by(4) {
        scatter = with_contour(
            scatter,
            &contour_segments(&xs, &ys, z.as_ref(), f64::from(level)),
            BLACK,
        );
    }
    let mut mesh = Plot3d::new()
        .title("(b) GMM probability density")
        .axis_labels("v2", "v4", "pdf")
        .view(-0.35, 0.5);
    for s in wireframe(&xs, &ys, z.as_ref(), 2) {
        mesh = mesh.series(s);
    }
    let path = figure_path("fig5_17_gmm.png");
    Figure::new(1, 2)
        .panel_size(620, 520)
        .panel(scatter)
        .panel(mesh)
        .save(&path)?;
    println!("wrote {}", path.display());

    // AIC of diagonal mixtures with 1–4 components (notebook).
    let diag = GmmOptions {
        covariance_type: CovarianceType::Diag,
        max_iter: 500,
        ..GmmOptions::default()
    };
    let mut fig = Figure::new(2, 2).panel_size(520, 420);
    for k in 1..=4 {
        let g = GaussianMixture::fit(dogcat.as_ref(), k, &diag, &mut r)?;
        let aic = g.aic(dogcat.as_ref())?;
        println!("diagonal GMM, {k} components: AIC = {aic:.2}");
        let mut p = Plot3d::new()
            .title(format!(
                "{k} component{}: AIC = {aic:.1}",
                if k > 1 { "s" } else { "" }
            ))
            .axis_labels("v2", "v4", "pdf")
            .view(-0.35, 0.5);
        for s in wireframe(&xs, &ys, density(&g, &xs, &ys)?.as_ref(), 2) {
            p = p.series(s);
        }
        fig = fig.panel(p);
    }
    let path = figure_path("gmm_aic_diag.png");
    fig.save(&path)?;
    println!("wrote {}", path.display());
    Ok(())
}
