//! Compare the Chapter 4 implementations with SciPy, scikit-learn and statsmodels
//! (`py/ch04_regression_reference.py`).
//! Run `pixi run test-ref` (exports the arrays, then runs ignored tests).

use ch04_regression::{line_data_x, line_data_y};
use skeg_lab::Mat;
use skeg_lab::core::linalg::{pinv, solve_lstsq};
use skeg_lab::core::stats::{histogram, trapezoid};
use skeg_lab::regression::{
    FitNorm, HuberOptions, LbfgsOptions, NelderMeadOptions, ar_fit, gradient_descent, huber, kfold,
    kl_divergence, line_fit, nelder_mead, ridge, vandermonde,
};
use skeg_lab::sparse::{LassoOptions, elastic_net, sqrt_lasso};
use skeg_lab_examples::reference_array;

/// A 1-D or 2-D reference array as a `Mat` (1-D arrays become a column).
fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(name);
    let r = shape[0];
    let c = shape.get(1).copied().unwrap_or(1);
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

fn reference_vec(name: &str) -> Vec<f64> {
    reference_array(name).1
}

/// `max |got − want| / max |want|`.
fn assert_close(name: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let err = got
        .iter()
        .zip(want)
        .fold(0.0f64, |m, (g, w)| m.max((g - w).abs()))
        / scale;
    println!("{name}: max relative error {err:.2e}");
    assert!(
        err < tol,
        "{name}: error {err:e}\n got {got:?}\nwant {want:?}"
    );
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn line_fits_match_fmin_step_for_step() {
    let x = line_data_x();
    for (outlier, name) in [
        (true, "ch04_linefit_outlier"),
        (false, "ch04_linefit_clean"),
    ] {
        let want = reference(name);
        let y = line_data_y(outlier);
        for (k, norm) in [FitNorm::LInf, FitNorm::L1, FitNorm::L2]
            .into_iter()
            .enumerate()
        {
            let fit = line_fit(&x, &y, norm, [1.0, 1.0], &NelderMeadOptions::default());
            assert_close(
                &format!("{name} {norm:?}"),
                &[fit.x[0], fit.x[1], fit.f],
                &[want[(k, 0)], want[(k, 1)], want[(k, 2)]],
                1e-12,
            );
            assert_eq!(
                fit.iterations,
                want[(k, 3)] as usize,
                "{name} {norm:?} iterations"
            );
            assert_eq!(
                fit.evaluations,
                want[(k, 4)] as usize,
                "{name} {norm:?} evaluations"
            );
        }
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn nelder_mead_rosenbrock_matches_fmin() {
    let want = reference_vec("ch04_nm_rosen");
    let m = nelder_mead(
        |p| (1.0 - p[0]).powi(2) + 100.0 * (p[1] - p[0] * p[0]).powi(2),
        &[-1.2, 1.0],
        &NelderMeadOptions::default(),
    );
    assert_close("rosenbrock", &[m.x[0], m.x[1], m.f], &want[..3], 1e-12);
    assert_eq!(
        [m.iterations, m.evaluations],
        [want[3] as usize, want[4] as usize]
    );
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn steepest_descent_matches_closed_form_iterates() {
    let want = reference("ch04_gd_quadratic");
    let path = gradient_descent(
        |p| p[0] * p[0] + 3.0 * p[1] * p[1],
        |p| vec![2.0 * p[0], 6.0 * p[1]],
        &[3.0, 2.0],
        want.nrows() - 1,
        1e-6,
    );
    assert_eq!(path.points.len(), want.nrows());
    for (k, p) in path.points.iter().enumerate() {
        assert_close(
            &format!("iterate {k}"),
            &[p[0], p[1], path.values[k]],
            &[want[(k, 0)], want[(k, 1)], want[(k, 2)]],
            1e-7,
        );
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn ridge_and_huber_match_sklearn() {
    let a = reference("ch04_robust_A");
    let b = reference_vec("ch04_robust_b");
    let fit = ridge(a.as_ref(), &b, 3.0, true).unwrap();
    let mut got = fit.coef.clone();
    got.push(fit.intercept);
    assert_close("ridge", &got, &reference_vec("ch04_ridge"), 1e-12);

    let opts = HuberOptions {
        lbfgs: LbfgsOptions {
            gtol: 1e-12,
            ..LbfgsOptions::default()
        },
        ..HuberOptions::default()
    };
    let fit = huber(a.as_ref(), &b, &opts).unwrap();
    assert!(fit.converged);
    let mut got = fit.model.coef.clone();
    got.extend([fit.model.intercept, fit.scale]);
    assert_close("huber", &got, &reference_vec("ch04_huber"), 1e-6);
    let mut outliers = fit.outliers;
    outliers.retain(|i| [5, 30, 61].contains(i));
    assert_eq!(outliers, [5, 30, 61]);
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn ridge_on_degree_19_library_matches_sklearn_predictions() {
    let x = skeg_lab::core::grid::linspace(0.0, 4.0, 100);
    let phi = vandermonde(&x, 20);
    let f = reference_vec("ch04_poly_f");
    let fit = ridge(phi.as_ref(), &f, 1.0, true).unwrap();
    // The coefficients are ill-determined (cond(Φ) ~ 1e16); the fitted curve is not.
    assert_close(
        "ridge poly prediction",
        &fit.predict(phi.as_ref()),
        &reference_vec("ch04_ridge_poly_pred"),
        1e-6,
    );
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn kfold_matches_sklearn() {
    let want: Vec<usize> = reference_vec("ch04_kfold_test")
        .iter()
        .map(|&v| v as usize)
        .collect();
    let got: Vec<usize> = kfold(23, 5).into_iter().flat_map(|f| f.test).collect();
    assert_eq!(got, want);
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn kl_divergence_from_histograms_matches_notebook() {
    let samples = reference("ch04_kl_samples");
    let x = reference_vec("ch04_kl_x");
    let edges = reference_vec("ch04_kl_edges");
    let hist = |k: usize| histogram(samples.col(k).iter().copied(), &edges);
    let normalize = |mut v: Vec<f64>| {
        for c in &mut v {
            *c += 0.01;
        }
        let area = trapezoid(&v, &x);
        for c in &mut v {
            *c /= area;
        }
        v
    };
    let f = normalize(hist(0));
    let g1 = normalize(hist(1));
    let g2 = normalize(
        hist(2)
            .iter()
            .zip(hist(3))
            .map(|(a, b)| a + 0.3 * b)
            .collect(),
    );
    let g3 = normalize(hist(4));
    let dens = reference("ch04_kl_densities");
    for (k, d) in [&f, &g1, &g2, &g3].into_iter().enumerate() {
        let want: Vec<f64> = dens.col(k).iter().copied().collect();
        assert_close(&format!("density {k}"), d, &want, 1e-13);
    }
    let kl: Vec<f64> = [&g1, &g2, &g3]
        .into_iter()
        .map(|g| kl_divergence(&x, &f, g).unwrap())
        .collect();
    assert_close("KL", &kl, &reference_vec("ch04_kl"), 1e-12);
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn ar_fits_and_information_criteria_match_statsmodels() {
    let y = reference_vec("ch04_ar_y");
    let want = reference("ch04_ar_fits");
    for p in 1..=3 {
        let fit = ar_fit(&y, p, 3).unwrap();
        let mut coef = [0.0; 3];
        coef[..p].copy_from_slice(&fit.coef);
        let got = [
            fit.constant,
            coef[0],
            coef[1],
            coef[2],
            fit.sigma2,
            fit.log_likelihood,
            fit.aic(),
            fit.bic(),
        ];
        let row: Vec<f64> = (0..8).map(|j| want[(p - 1, j)]).collect();
        assert_close(&format!("AR({p})"), &got, &row, 1e-10);
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn sqrt_lasso_matches_cvxpy() {
    let a = reference("ch04_sqrt_A");
    let b = reference("ch04_sqrt_b");
    let want = reference("ch04_sqrt_x");
    for (k, lambda) in [0.1, 0.5].into_iter().enumerate() {
        let sol = sqrt_lasso(a.as_ref(), b.as_ref(), lambda, 1e-14).unwrap();
        assert!(sol.converged);
        let got: Vec<f64> = sol.x.col(0).iter().copied().collect();
        let w: Vec<f64> = want.col(k).iter().copied().collect();
        // The interior-point solution is accurate to ~1e-6; compare objectives too.
        assert_close(&format!("sqrt lasso λ = {lambda}"), &got, &w, 1e-5);
        let objective = sol.residual_norm + lambda * got.iter().map(|v| v.abs()).sum::<f64>();
        let cvx = reference_vec("ch04_sqrt_obj")[k];
        println!("  objective: ours {objective:.15} cvxpy {cvx:.15}");
        assert!(objective <= cvx * (1.0 + 1e-12), "{objective} > {cvx}");
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn elastic_net_matches_sklearn() {
    let a = reference("ch04_enet_A");
    let b = reference_vec("ch04_enet_b");
    let want = reference("ch04_enet");
    let opts = LassoOptions {
        tol: 1e-12,
        max_iter: 1_000_000,
        ..LassoOptions::default()
    };
    for (k, (alpha, ratio)) in [(0.1, 0.5), (0.05, 0.1), (0.2, 0.9)]
        .into_iter()
        .enumerate()
    {
        let fit = elastic_net(a.as_ref(), &b, alpha, ratio, &opts).unwrap();
        let mut got = fit.coef.clone();
        got.push(fit.intercept);
        let row: Vec<f64> = (0..want.ncols()).map(|j| want[(k, j)]).collect();
        assert_close(
            &format!("elastic net α={alpha} ρ={ratio}"),
            &got,
            &row,
            1e-9,
        );
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn degree_19_fits_match_numpy_and_sklearn() {
    let x = skeg_lab::core::grid::linspace(0.0, 4.0, 100);
    let phi = vandermonde(&x, 20);
    let f = reference_vec("ch04_cmp_f");
    let fm = Mat::from_fn(100, 1, |i, _| f[i]);
    let fitted = |coef: &Mat| -> Vec<f64> { (&phi * coef).col(0).iter().copied().collect() };
    let pinv_fit = fitted(&(pinv(phi.as_ref()).unwrap() * &fm));
    // cond(Φ) ≈ 1e16: two SVD implementations agree on the fit to ~1e-6.
    assert_close(
        "pinv fit",
        &pinv_fit,
        &reference_vec("ch04_cmp_pinv_fit"),
        1e-5,
    );
    // NumPy's lstsq is SVD-based with the same cut-off as pinv, so it matches pinv;
    // QR (MATLAB's backslash) keeps every direction and fits the noise a little more.
    assert_close(
        "lstsq vs pinv fit",
        &pinv_fit,
        &reference_vec("ch04_cmp_lstsq_fit"),
        1e-5,
    );
    let qr_fit = fitted(&solve_lstsq(phi.as_ref(), fm.as_ref()));
    let rss = |fit: &[f64]| -> f64 { fit.iter().zip(&f).map(|(a, b)| (a - b).powi(2)).sum() };
    println!("RSS: QR {:.6e}, pinv {:.6e}", rss(&qr_fit), rss(&pinv_fit));
    assert!(rss(&qr_fit) <= rss(&pinv_fit) * (1.0 + 1e-9));
    let opts = LassoOptions {
        tol: 1e-12,
        max_iter: 1_000_000,
        ..LassoOptions::default()
    };
    let en = elastic_net(phi.as_ref(), &f, 1.0, 0.1, &opts).unwrap();
    assert_close(
        "elastic net fit",
        &en.predict(phi.as_ref()),
        &reference_vec("ch04_cmp_enet_fit"),
        1e-6,
    );
}
