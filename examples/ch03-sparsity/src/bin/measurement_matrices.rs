//! Section 3.4: measurement matrices for compressed sensing (Figs. 3.7, 3.8).
//!
//! A 3-sparse signal in the 32-point DCT basis `Ψ` is measured 14 times through
//! different `C`. Random point samples and Gaussian or Bernoulli projections are
//! incoherent with `Ψ`, and basis pursuit recovers `s` exactly. Measuring the
//! highest DCT frequencies is coherent with `Ψ` and fails. The pseudo-inverse never
//! finds the sparse answer.
//!
//! Run: `cargo run -p ch03-sparsity --bin measurement_matrices`

use ch03_sparsity::{cc2_colormap, figure_path, permutation, randn_mat, rng};
use skeg_lab::Mat;
use skeg_lab::core::linalg::{hstack, pinv};
use skeg_lab::plot::{Colormap, Figure, ImagePlot};
use skeg_lab::sparse::{BpOptions, basis_pursuit};
use skeg_lab::spectral::{dct_matrix, idct_matrix};

fn mul(a: &Mat, x: &[f64]) -> Vec<f64> {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)] * x[j]).sum())
        .collect()
}

fn column(v: &[f64]) -> Mat {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// Recover `s` from `y = C Ψ s` by basis pursuit; print and return the error.
fn recover(name: &str, c: &Mat, psi: &Mat, s: &[f64]) -> anyhow::Result<Vec<f64>> {
    let theta = c * psi;
    let y = mul(&theta, s);
    let sol = basis_pursuit(theta.as_ref(), &y, 0.0, &BpOptions::default())?;
    let err = sol
        .x
        .iter()
        .zip(s)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
        / s.iter().map(|v| v * v).sum::<f64>().sqrt();
    println!("{name:<22} L1 recovery error {err:.2e}");
    Ok(sol.x)
}

fn main() -> anyhow::Result<()> {
    let (p, n) = (14, 32);
    let cmap = cc2_colormap()?;
    let img = |m: Mat, title: &str, cmap: &Colormap| {
        ImagePlot::new(m)
            .title(title)
            .colormap(cmap.clone())
            .stretch()
    };
    let psi = dct_matrix(n);
    let mut r = rng(14);
    let perm: Vec<usize> = permutation(n, &mut r).into_iter().take(p).collect();
    let point = Mat::from_fn(p, n, |i, j| f64::from(u8::from(perm[i] == j)));
    let mut s = vec![0.0; n];
    s[2] = 1.4;
    s[13] = 0.7;
    s[27] = 2.2;

    let theta = &point * &psi;
    let y = mul(&theta, &s);
    let s_l2 = mul(&pinv(theta.as_ref())?, &y);
    let s_l1 = recover("random point samples", &point, &psi, &s)?;
    let gauss = randn_mat(p, n, &mut r);
    recover("Gaussian", &gauss, &psi, &s)?;
    let g2 = randn_mat(p, n, &mut r);
    let bernoulli = Mat::from_fn(p, n, |i, j| f64::from(u8::from(g2[(i, j)] > 0.0)));
    recover("Bernoulli", &bernoulli, &psi, &s)?;
    let g3 = randn_mat(p, n, &mut r);
    let sparse_bern = Mat::from_fn(p, n, |i, j| f64::from(u8::from(g3[(i, j)] > 1.0)));
    recover("sparse Bernoulli", &sparse_bern, &psi, &s)?;
    let idct = idct_matrix(n);
    let coherent = idct.subrows(n - p, p).to_owned();
    recover("top DCT frequencies", &coherent, &psi, &s)?;

    let vectors = hstack(&[
        column(&s).as_ref(),
        column(&s_l2).as_ref(),
        column(&s_l1).as_ref(),
    ]);
    let fig = Figure::new(3, 4)
        .panel_size(420, 300)
        .panel(img(psi.clone(), "Ψ = dct(I)", &cmap))
        .panel(img(point, "C: point samples", &cmap))
        .panel(img(theta, "Θ = CΨ", &cmap))
        .panel(img(vectors, "s | s_L2 | s_L1", &cmap))
        .panel(img(gauss.clone(), "C: Gaussian", &cmap))
        .panel(img(&gauss * &psi, "Θ: Gaussian", &cmap))
        .panel(img(bernoulli.clone(), "C: Bernoulli", &cmap))
        .panel(img(&bernoulli * &psi, "Θ: Bernoulli", &cmap))
        .panel(img(sparse_bern.clone(), "C: sparse Bernoulli", &cmap))
        .panel(img(&sparse_bern * &psi, "Θ: sparse Bernoulli", &cmap))
        .panel(img(coherent.clone(), "C: top DCT rows (bad)", &cmap))
        .panel(img(&coherent * &psi, "Θ: top DCT rows (bad)", &cmap));
    let path = figure_path("measurement_matrices.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
