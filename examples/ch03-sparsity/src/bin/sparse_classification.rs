//! Section 3.6: sparse representation for face recognition (Figs. 3.14–3.18).
//!
//! A test face is written as a sparse combination of 600 downsampled training faces
//! (30 of each of 20 people) by basis pursuit denoising. The person whose faces alone
//! best reconstruct the test image is the classification. The test face (person 7) is
//! tried clean, with a mustache, with 30% of its pixels replaced by noise, and with
//! additive Gaussian noise; least squares is shown last for contrast.
//!
//! Run: `cargo run --release -p ch03-sparsity --bin sparse_classification`

use ch03_sparsity::{
    Faces, N_PEOPLE, N_TRAIN, SrcSplit, downsample_face, figure_path, mustache_mask, permutation,
    randn, rng, src_library,
};
use rand::RngExt;
use skeg_lab::Mat;
use skeg_lab::core::linalg::pinv;
use skeg_lab::plot::{Figure, ImagePlot, LinePlot, PALETTE, Series};
use skeg_lab::sparse::{BpOptions, basis_pursuit, class_residuals};

fn mul(a: &Mat, x: &[f64]) -> Vec<f64> {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)] * x[j]).sum())
        .collect()
}

fn main() -> anyhow::Result<()> {
    let f = Faces::load()?;
    let split = SrcSplit::new(&f);
    let (theta, norms) = src_library(&f, &split.train);
    let x1: Vec<f64> = split.test.col(125).iter().copied().collect();
    let mask = mustache_mask(&f)?;
    let x2: Vec<f64> = x1.iter().zip(&mask).map(|(a, b)| a * b).collect();
    let mut r = rng(7);
    let npix = x1.len();
    let mut x3 = x1.clone();
    for i in permutation(npix, &mut r).into_iter().take(3 * npix / 10) {
        x3[i] = (255.0 * r.random::<f64>()).trunc();
    }
    let noise = randn(npix, &mut r);
    let x4: Vec<f64> = x1.iter().zip(&noise).map(|(a, e)| a + 50.0 * e).collect();

    let people: Vec<f64> = (1..=N_PEOPLE).map(|k| k as f64).collect();
    let mut fig = Figure::new(5, 4).panel_size(380, 340);
    let row = |fig: Figure, name: &str, x: &[f64], c: &[f64]| -> anyhow::Result<Figure> {
        let err = class_residuals(split.train.as_ref(), c, N_TRAIN, x)?;
        let best = (0..N_PEOPLE)
            .min_by(|&i, &j| err[i].total_cmp(&err[j]))
            .unwrap_or(0);
        println!("{name:<22} classified as person {} (truth: 7)", best + 1);
        let recon = mul(&split.train, c);
        Ok(fig
            .panel(ImagePlot::new(f.image(x)).title(name.to_string()).stretch())
            .panel(
                LinePlot::new()
                    .title("coefficients")
                    .series(Series::indexed(c).width(1)),
            )
            .panel(
                ImagePlot::new(f.image(&recon))
                    .title("reconstruction")
                    .stretch(),
            )
            .panel(
                LinePlot::new()
                    .title(format!("class residuals: person {}", best + 1))
                    .series(Series::bars(&people, &err).color(PALETTE[0])),
            ))
    };
    for (name, x, eps) in [
        ("clean", &x1, 0.01),
        ("mustache", &x2, 500.0),
        ("30% occluded", &x3, 1000.0),
        ("noisy", &x4, 10.0),
    ] {
        let y = downsample_face(&f, x);
        let sol = basis_pursuit(theta.as_ref(), &y, eps, &BpOptions::default())?;
        let c: Vec<f64> = sol.x.iter().zip(&norms).map(|(s, n)| s / n).collect();
        fig = row(fig, name, x, &c)?;
    }
    // Least squares on the full-resolution faces spreads weight over everyone. (The
    // notebook also divides these coefficients by the library's column norms, though
    // they multiply the unscaled training faces; that is left out here.)
    let c_l2 = mul(&pinv(split.train.as_ref())?, &x4);
    fig = row(fig, "noisy, least squares", &x4, &c_l2)?;

    let path = figure_path("sparse_classification.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
