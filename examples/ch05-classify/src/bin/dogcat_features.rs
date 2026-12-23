//! Section 5.1, SVD features of the dog and cat images (Codes 5.2–5.4,
//! Figs. 5.2–5.6).
//!
//! The data are 80 dogs and 80 cats, 64 × 64 pixels (`dogData.mat`, `catData.mat`),
//! and the same images after a wavelet transform, 32 × 32 coefficients
//! (`dogData_w.mat`, `catData_w.mat`). Each set is decomposed as
//! `svd(CD − mean(CD(:)))`: the columns of `U` are the features ("eigen-pets") and
//! row `j` of `V` holds the loadings of image `j` on them.
//!
//! * `fig5_2_examples.png`: the first 20 dogs and the first 20 cats.
//! * `fig5_3_modes_raw.png`: the first four columns of `U` for the raw images.
//! * `fig5_4_modes_wavelet.png`: the same for the wavelet images.
//! * `fig5_5_histograms.png`: histograms of the loadings on modes 1–4 for dogs
//!   (green) and cats (magenta), raw (left) and wavelet (right).
//! * `fig5_6_projection.png`: every image projected on modes 1–3, raw (top) and
//!   wavelet (bottom).
//!
//! The histograms use MATLAB's `hist(v, xbin)` rule, which puts values beyond the
//! outer bin centres into the end bins; the notebook's `np.histogram` with edges
//! drops them instead (a handful of loadings exceed ±0.25). The singular vectors'
//! signs follow [`ch05_classify::orient_dogs_low`]. The notebook flips and rotates the
//! images (`rot90(flipud(...))` of a C-order reshape, which mirrors them left to
//! right); here they are shown upright as MATLAB's `reshape` gives them.

use ch05_classify::{
    GREEN, MAGENTA, col, column_image, features, figure_path, hot, load_dogs_cats,
    load_dogs_cats_wavelet,
};
use skeg_lab::Mat;
use skeg_lab::plot::{Figure, ImagePlot, LinePlot, Plot3d, Series, Series3d};

/// A `rows × cols` mosaic of images `first..` of `cd` (each `side × side`).
fn mosaic(cd: &Mat, first: usize, rows: usize, cols: usize, side: usize) -> Mat {
    let mut m = Mat::zeros(rows * side, cols * side);
    for r in 0..rows {
        for c in 0..cols {
            let img = column_image(cd.col(first + r * cols + c).iter().copied(), side);
            for i in 0..side {
                for j in 0..side {
                    m[(r * side + i, c * side + j)] = img[(i, j)];
                }
            }
        }
    }
    m
}

/// MATLAB `hist(values, centres)`: nearest-centre counts, outliers in the end bins.
fn matlab_hist(values: &[f64], centres: &[f64]) -> Vec<f64> {
    let mut counts = vec![0.0; centres.len()];
    for &v in values {
        // Edges are the midpoints between centres.
        let k = centres
            .windows(2)
            .take_while(|w| v > f64::midpoint(w[0], w[1]))
            .count();
        counts[k] += 1.0;
    }
    counts
}

fn main() -> anyhow::Result<()> {
    let raw = load_dogs_cats()?;
    let wave = load_dogs_cats_wavelet()?;
    println!(
        "raw images {} × {}, wavelet {} × {}",
        raw.nrows(),
        raw.ncols(),
        wave.nrows(),
        wave.ncols()
    );
    let f_raw = features(raw.as_ref())?;
    let f_wave = features(wave.as_ref())?;
    let energy = |s: &[f64], k: usize| {
        s[..k].iter().map(|v| v * v).sum::<f64>() / s.iter().map(|v| v * v).sum::<f64>()
    };
    println!(
        "first 4 modes hold {:.1}% (raw) and {:.1}% (wavelet) of the energy",
        100.0 * energy(&f_raw.s, 4),
        100.0 * energy(&f_wave.s, 4)
    );

    // Fig. 5.2.
    let path = figure_path("fig5_2_examples.png");
    Figure::new(1, 2)
        .panel_size(520, 430)
        .panel(ImagePlot::new(mosaic(&raw, 0, 4, 5, 64)).title("dogs 1–20"))
        .panel(ImagePlot::new(mosaic(&raw, 80, 4, 5, 64)).title("cats 1–20"))
        .save(&path)?;
    println!("wrote {}", path.display());

    // Figs. 5.3 and 5.4.
    for (svd, side, name, what) in [
        (&f_raw, 64, "fig5_3_modes_raw.png", "raw"),
        (&f_wave, 32, "fig5_4_modes_wavelet.png", "wavelet"),
    ] {
        let mut fig = Figure::new(2, 2).panel_size(360, 360);
        for (k, tag) in ["(a)", "(b)", "(c)", "(d)"].iter().enumerate() {
            let img = column_image(svd.u.col(k).iter().copied(), side);
            fig = fig.panel(
                ImagePlot::new(img)
                    .colormap(hot())
                    .title(format!("{tag} {what} mode {}", k + 1)),
            );
        }
        let path = figure_path(name);
        fig.save(&path)?;
        println!("wrote {}", path.display());
    }

    // Fig. 5.5.
    let xbin = skeg_lab::core::grid::linspace(-0.25, 0.25, 20);
    let mut fig = Figure::new(4, 2).panel_size(420, 220);
    for k in 0..4 {
        for (svd, what) in [(&f_raw, "raw"), (&f_wave, "wavelet")] {
            let v = col(svd.v.as_ref(), k);
            let dogs = matlab_hist(&v[..80], &xbin);
            let cats = matlab_hist(&v[80..], &xbin);
            fig = fig.panel(
                LinePlot::new()
                    .title(format!("{what}, mode {}", k + 1))
                    .series(Series::line(&xbin, &dogs).color(GREEN).label("dogs"))
                    .series(Series::line(&xbin, &cats).color(MAGENTA).label("cats")),
            );
        }
    }
    let path = figure_path("fig5_5_histograms.png");
    fig.save(&path)?;
    println!("wrote {}", path.display());

    // Fig. 5.6.
    let mut fig = Figure::new(2, 1).panel_size(700, 520);
    for (svd, what) in [(&f_raw, "raw images"), (&f_wave, "wavelet images")] {
        let v = &svd.v;
        let part =
            |rows: std::ops::Range<usize>, k: usize| rows.map(|i| v[(i, k)]).collect::<Vec<_>>();
        fig = fig.panel(
            Plot3d::new()
                .title(format!("{what}: projection on modes 1–3"))
                .axis_labels("PC1", "PC2", "PC3")
                .view(-0.8, 0.3)
                .series(
                    Series3d::points(&part(0..80, 0), &part(0..80, 1), &part(0..80, 2))
                        .color(GREEN)
                        .label("dogs"),
                )
                .series(
                    Series3d::points(&part(80..160, 0), &part(80..160, 1), &part(80..160, 2))
                        .color(MAGENTA)
                        .label("cats"),
                ),
        );
    }
    let path = figure_path("fig5_6_projection.png");
    fig.save(&path)?;
    println!("wrote {}", path.display());
    Ok(())
}
