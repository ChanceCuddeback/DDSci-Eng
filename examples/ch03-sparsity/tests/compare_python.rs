//! Compare `skeg_lab::sparse` (and the Chapter 3 helpers in `skeg_lab::spectral` and
//! `skeg_lab::core`) against `py/ch03_sparsity_reference.py`, which re-runs the book's
//! notebooks with fixed seeds and solves their convex programs exactly with cvxpy.
//! The Python random inputs are loaded here, so both sides solve the same problems.
//!
//! Run `pixi run test-ref`, or `pixi run export-ref` then
//! `cargo test -p ch03-sparsity -- --ignored --nocapture`.

use ch03_sparsity as ex;
use skeg_lab::Mat;
use skeg_lab::core::image_io::{GrayMethod, load_grayscale_with};
use skeg_lab::core::linalg::{pinv, relative_error, solve_lstsq};
use skeg_lab::sparse::{
    AdmmOptions, BpOptions, LassoOptions, RpcaOptions, basis_pursuit, class_residuals, cosamp,
    debias, l1_regression, lasso, lasso_cv, qr_sensors, rpca,
};
use skeg_lab::spectral::{
    dct_matrix, dct_matrix_rows, fft2, fft2_compress_spectrum, idct, idct_matrix,
};
use skeg_lab_examples::reference_array;

fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(&format!("ch03_{name}"));
    let r = shape[0];
    let c = shape.get(1).copied().unwrap_or(1);
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

fn reference_vec(name: &str) -> Vec<f64> {
    reference_array(&format!("ch03_{name}")).1
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "indices saved as float64"
)]
fn reference_indices(name: &str) -> Vec<usize> {
    reference_vec(name)
        .into_iter()
        .map(|v| v as usize)
        .collect()
}

fn column(v: &[f64]) -> Mat {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn mul(a: &Mat, x: &[f64]) -> Vec<f64> {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)] * x[j]).sum())
        .collect()
}

fn check(name: &str, got: &Mat, want: &Mat, tol: f64) {
    assert_eq!(
        (got.nrows(), got.ncols()),
        (want.nrows(), want.ncols()),
        "{name}: shape"
    );
    let err = relative_error(want.as_ref(), got.as_ref());
    println!("{name:<32} relative error {err:.2e}");
    assert!(err <= tol, "{name}: relative error {err:e} exceeds {tol:e}");
}

fn check_vec(name: &str, got: &[f64], want: &[f64], tol: f64) {
    check(name, &column(got), &column(want), tol);
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn jelly_compression() {
    let img = load_grayscale_with(ex::data_path("jelly.jpg"), GrayMethod::Mean).unwrap();
    let c = fft2_compress_spectrum(&fft2(img.as_ref()), 0.05);
    let kept = reference_indices("jelly_kept")[0];
    println!("{:<32} {} (Python {kept})", "coefficients kept", c.kept);
    assert_eq!(c.kept, kept);
    let sub = Mat::from_fn(
        c.image.nrows().div_ceil(8),
        c.image.ncols().div_ceil(8),
        |i, j| c.image[(8 * i, 8 * j)],
    );
    check(
        "compressed image",
        &sub,
        &reference("jelly_compressed"),
        1e-12,
    );
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn underdetermined() {
    let theta = reference("under_theta");
    let y = reference_vec("under_y");
    let sol = basis_pursuit(theta.as_ref(), &y, 0.0, &BpOptions::default()).unwrap();
    println!(
        "{:<32} {} iterations, certified {}",
        "basis pursuit", sol.iterations, sol.certified
    );
    assert!(sol.certified);
    check_vec("s_L1", &sol.x, &reference_vec("under_s_l1"), 1e-10);
    let l2 = mul(&pinv(theta.as_ref()).unwrap(), &y);
    check_vec("s_L2 (pinv)", &l2, &reference_vec("under_s_l2"), 1e-12);
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn audio_compressed_sensing() {
    let perm = reference_indices("audio_perm");
    let n = 4096;
    let theta = dct_matrix_rows(n, &perm);
    check(
        "Theta = dct(I)[perm]",
        &theta,
        &reference("audio_psi_rows"),
        1e-13,
    );
    let (_, x) = ex::two_tone(n);
    let y: Vec<f64> = perm.iter().map(|&i| x[i]).collect();

    let s = cosamp(theta.as_ref(), &y, 10, 1e-10, 10).unwrap();
    let want = reference_vec("audio_s_cosamp");
    let support = |v: &[f64]| (0..v.len()).filter(|&i| v[i] != 0.0).collect::<Vec<_>>();
    println!("{:<32} {:?}", "CoSaMP support", support(&s.x));
    assert_eq!(support(&s.x), support(&want));
    check_vec("CoSaMP s", &s.x, &want, 1e-10);
    check_vec(
        "CoSaMP idct(s)",
        &idct(&s.x),
        &reference_vec("audio_x_cosamp"),
        1e-10,
    );

    let bp = basis_pursuit(theta.as_ref(), &y, 0.0, &BpOptions::default()).unwrap();
    println!(
        "{:<32} {} iterations, certified {}",
        "basis pursuit", bp.iterations, bp.certified
    );
    check_vec("BP s", &bp.x, &reference_vec("audio_s_bp"), 1e-12);
    check_vec(
        "BP idct(s)",
        &idct(&bp.x),
        &reference_vec("audio_x_bp"),
        1e-12,
    );
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn measurement_matrices() {
    let n = 32;
    let psi = dct_matrix(n);
    check("Psi = dct(I)", &psi, &reference("mat_psi"), 1e-14);
    check("idct(I)", &idct_matrix(n), &reference("mat_idct"), 1e-14);
    let perm = reference_indices("mat_perm");
    let mut s = vec![0.0; n];
    s[2] = 1.4;
    s[13] = 0.7;
    s[27] = 2.2;
    let theta = dct_matrix_rows(n, &perm);
    let y = mul(&theta, &s);
    let l2 = mul(&pinv(theta.as_ref()).unwrap(), &y);
    check_vec("s_L2", &l2, &reference_vec("mat_s_l2"), 1e-12);
    let l1 = basis_pursuit(theta.as_ref(), &y, 0.0, &BpOptions::default()).unwrap();
    check_vec(
        "s_L1 (point measurements)",
        &l1.x,
        &reference_vec("mat_s_l1"),
        1e-10,
    );
    check_vec("s_L1 recovers s", &l1.x, &s, 1e-10);

    let g = reference("mat_gauss");
    let theta = &g * &psi;
    let y = mul(&theta, &s);
    let l1 = basis_pursuit(theta.as_ref(), &y, 0.0, &BpOptions::default()).unwrap();
    check_vec(
        "s_L1 (Gaussian)",
        &l1.x,
        &reference_vec("mat_gauss_s_l1"),
        1e-10,
    );
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn robust_regression() {
    let x = reference("robust_x");
    let b = reference_vec("robust_b");
    let want = reference_vec("robust_slopes");
    // The notebook fits the clean line before corrupting the last point.
    let clean = reference_vec("robust_b_clean");
    let ls = |a: &Mat, b: &[f64]| solve_lstsq(a.as_ref(), column(b).as_ref())[(0, 0)];
    let fit = l1_regression(x.as_ref(), &b, &AdmmOptions::default()).unwrap();
    assert!(fit.certified);
    check_vec(
        "slopes (true, corrupt, L1)",
        &[ls(&x, &clean), ls(&x, &b), fit.x[0]],
        &want,
        1e-12,
    );
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn lasso_cross_validation() {
    let a = reference("lasso_a");
    let b = reference_vec("lasso_b");
    let alphas = reference_vec("lasso_alphas");
    let opts = LassoOptions {
        tol: 1e-12,
        max_iter: 1_000_000,
        ..LassoOptions::default()
    };
    let cv = lasso_cv(a.as_ref(), &b, &alphas, 10, &opts).unwrap();
    check_vec(
        "mean CV score",
        &cv.mean_score,
        &reference_vec("lasso_mean_score"),
        1e-12,
    );
    check_vec(
        "std CV score",
        &cv.std_score,
        &reference_vec("lasso_std_score"),
        1e-12,
    );
    let best = reference_vec("lasso_best");
    println!(
        "{:<32} {} (Python {})",
        "best alpha", cv.best_alpha, best[0]
    );
    assert!((cv.best_alpha - best[0]).abs() <= 1e-15 * best[0]);
    let fit = lasso(a.as_ref(), &b, cv.best_alpha, &opts).unwrap();
    check_vec(
        "coefficients",
        &fit.coef,
        &reference_vec("lasso_coef"),
        1e-12,
    );
    check_vec("intercept", &[fit.intercept], &best[1..], 1e-12);
    let d = debias(a.as_ref(), &b, &fit.coef).unwrap();
    check_vec("debiased", &d, &reference_vec("lasso_debiased"), 1e-12);
    let l2 = mul(&pinv(a.as_ref()).unwrap(), &b);
    check_vec("least squares", &l2, &reference_vec("lasso_l2"), 1e-12);
}

#[test]
#[ignore = "needs `pixi run export-ref` and the book data"]
fn sparse_representation_classification() {
    let f = ex::Faces::load().unwrap();
    let split = ex::SrcSplit::new(&f);
    let (theta, norms) = ex::src_library(&f, &split.train);
    check(
        "Theta (downsampled library)",
        &theta,
        &reference("src_theta"),
        1e-13,
    );
    check_vec(
        "mustache mask",
        &ex::mustache_mask(&f).unwrap(),
        &reference_vec("src_mustache"),
        0.0,
    );
    let opts = BpOptions::default();
    for (k, eps) in [(1, 0.01), (2, 500.0), (3, 1000.0), (4, 10.0)] {
        let x = reference_vec(&format!("src_x{k}"));
        let y = ex::downsample_face(&f, &x);
        check_vec(
            &format!("case {k}: y"),
            &y,
            &reference_vec(&format!("src_y{k}")),
            1e-13,
        );
        let sol = basis_pursuit(theta.as_ref(), &y, eps, &opts).unwrap();
        println!(
            "{:<32} {} homotopy steps, certified {}",
            format!("case {k}: BPDN eps {eps}"),
            sol.iterations,
            sol.certified
        );
        assert!(sol.certified);
        check_vec(
            &format!("case {k}: s"),
            &sol.x,
            &reference_vec(&format!("src_s{k}")),
            1e-11,
        );
        // Residuals per class, with coefficients mapped back to the unscaled faces.
        let c: Vec<f64> = sol.x.iter().zip(&norms).map(|(s, n)| s / n).collect();
        let err = class_residuals(split.train.as_ref(), &c, ex::N_TRAIN, &x).unwrap();
        check_vec(
            &format!("case {k}: class residuals"),
            &err,
            &reference_vec(&format!("src_err{k}")),
            1e-12,
        );
    }
}

#[test]
#[ignore = "needs `pixi run export-ref` and the book data"]
fn robust_pca() {
    let f = ex::Faces::load().unwrap();
    let x = f.columns(0..f.nfaces[0]);
    let out = rpca(x.as_ref(), &RpcaOptions::default()).unwrap();
    let iters = reference_indices("rpca_iterations")[0];
    println!("{:<32} {} (Python {iters})", "iterations", out.iterations);
    assert!(out.converged);
    assert!(out.iterations.abs_diff(iters) <= 2);
    let cols = [2, 3, 13, 14, 16, 17, 18, 19, 20, 31, 42];
    let pick = |m: &Mat| Mat::from_fn(m.nrows(), cols.len(), |i, j| m[(i, cols[j])]);
    check("L", &pick(&out.low_rank), &reference("rpca_l"), 1e-11);
    check("S", &pick(&out.sparse), &reference("rpca_s"), 1e-10);
}

#[test]
#[ignore = "needs `pixi run export-ref` and the book data"]
fn sensor_placement() {
    let f = ex::Faces::load().unwrap();
    let setup = ex::SensorSetup::new(&f, 100).unwrap();
    let sensors = qr_sensors(setup.basis.as_ref(), 100).unwrap();
    let want = reference_indices("sensors_qr");
    let same = sensors
        .iter()
        .zip(&want)
        .take_while(|(a, b)| a == b)
        .count();
    println!("{:<32} first {same} of 100 agree", "QR pivots");
    assert_eq!(sensors, want);
    let recon = setup.reconstruct(&sensors).unwrap();
    check_vec(
        "reconstruction",
        &recon,
        &reference_vec("sensors_recon"),
        1e-12,
    );
}
