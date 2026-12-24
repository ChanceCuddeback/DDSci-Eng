//! Section 3.8: sparse sensor placement (Figs. 3.21, 3.22).
//!
//! A face outside the training set is reconstructed in a 100-mode eigenface basis
//! from just 100 of its 32256 pixels. Pixels chosen by QR column pivoting of `Ψ_rᵀ`
//! keep `CΨ_r` well conditioned and give a faithful reconstruction; the same number
//! of random pixels does far worse.
//!
//! Run: `cargo run --release -p ch03-sparsity --bin sensor_placement`

use ch03_sparsity::{Faces, SensorSetup, figure_path, permutation, rng};
use skeg_lab::Mat;
use skeg_lab::decomp::Svd;
use skeg_lab::plot::{Figure, ImagePlot};
use skeg_lab::sparse::qr_sensors;
use skeg_lab_examples::timed;

/// Condition number of `CΨ_r`.
fn condition(basis: &Mat, sensors: &[usize]) -> anyhow::Result<f64> {
    let rows = Mat::from_fn(sensors.len(), basis.ncols(), |i, j| basis[(sensors[i], j)]);
    let s = Svd::new(rows.as_ref())?.s;
    Ok(s[0] / s[s.len() - 1])
}

/// The face with each sensor drawn as a white 3 × 3 square.
fn with_sensors(f: &Faces, face: &[f64], sensors: &[usize]) -> Mat {
    let mut img = f.image(face);
    for &s in sensors {
        let (i, j) = (s % f.n, s / f.n);
        for di in i.saturating_sub(1)..=(i + 1).min(f.n - 1) {
            for dj in j.saturating_sub(1)..=(j + 1).min(f.m - 1) {
                img[(di, dj)] = 255.0;
            }
        }
    }
    img
}

fn main() -> anyhow::Result<()> {
    let r = 100;
    let f = Faces::load()?;
    let setup = timed("eigenfaces", || SensorSetup::new(&f, r))?;
    let qr = qr_sensors(setup.basis.as_ref(), r)?;
    let random: Vec<usize> = permutation(setup.test.len(), &mut rng(38))
        .into_iter()
        .take(r)
        .collect();

    let err = |xr: &[f64]| {
        let num: f64 = setup
            .test
            .iter()
            .zip(xr)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        (num / setup.test.iter().map(|a| a * a).sum::<f64>()).sqrt()
    };
    // The best any r-mode reconstruction can do: projection onto Ψ_r.
    let fluct: Vec<f64> = setup
        .test
        .iter()
        .zip(&setup.mean)
        .map(|(a, b)| a - b)
        .collect();
    let basis = &setup.basis;
    let coeffs: Vec<f64> = (0..r)
        .map(|k| (0..fluct.len()).map(|i| basis[(i, k)] * fluct[i]).sum())
        .collect();
    let projection: Vec<f64> = (0..fluct.len())
        .map(|i| setup.mean[i] + (0..r).map(|k| basis[(i, k)] * coeffs[k]).sum::<f64>())
        .collect();
    let x_qr = setup.reconstruct(&qr)?;
    let x_rand = setup.reconstruct(&random)?;
    println!("projection onto {r} modes: error {:.3}", err(&projection));
    println!(
        "QR sensors:     error {:.3}, cond(CΨ) = {:.1}",
        err(&x_qr),
        condition(basis, &qr)?
    );
    println!(
        "random sensors: error {:.3}, cond(CΨ) = {:.1}",
        err(&x_rand),
        condition(basis, &random)?
    );

    let shown = |v: &[f64]| f.image(v);
    let fig = Figure::new(2, 3)
        .panel_size(300, 340)
        .panel(
            ImagePlot::new(shown(&setup.test))
                .title("Test face")
                .range(0.0, 255.0),
        )
        .panel(
            ImagePlot::new(with_sensors(&f, &setup.test, &qr))
                .title("QR sensors")
                .range(0.0, 255.0),
        )
        .panel(
            ImagePlot::new(shown(&x_qr))
                .title(format!("From QR ({:.0}%)", 100.0 * err(&x_qr)))
                .range(0.0, 255.0),
        )
        .panel(
            ImagePlot::new(shown(&projection))
                .title(format!("Projection ({:.0}%)", 100.0 * err(&projection)))
                .range(0.0, 255.0),
        )
        .panel(
            ImagePlot::new(with_sensors(&f, &setup.test, &random))
                .title("Random sensors")
                .range(0.0, 255.0),
        )
        .panel(
            ImagePlot::new(shown(&x_rand))
                .title(format!("From random ({:.0}%)", 100.0 * err(&x_rand)))
                .range(0.0, 255.0),
        );
    let path = figure_path("sensor_placement.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
