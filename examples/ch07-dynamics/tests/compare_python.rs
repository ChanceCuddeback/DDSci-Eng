//! Compare the Chapter 7 implementations with the notebooks' NumPy code
//! (`py/ch07_dynamics_reference.py`).
//! Run `pixi run test-ref` (exports the arrays, then runs ignored tests).

use skeg_lab::Mat;
use skeg_lab::core::matlab::load_mat;
use skeg_lab::dynamics::Dynamics;
use skeg_lab::dynamics::systems::Lorenz;
use skeg_lab::sysid::{Sindy, dmd, havok, polynomial_library, shift_pair};
use skeg_lab_examples::reference_array;

/// A 1-D or 2-D reference array as a `Mat` (1-D arrays become a column).
fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(name);
    let r = shape[0];
    let c = shape.get(1).copied().unwrap_or(1);
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

/// `max |got − want| / max |want|` over two matrices.
fn rel_err(got: &Mat, want: &Mat) -> f64 {
    assert_eq!((got.nrows(), got.ncols()), (want.nrows(), want.ncols()));
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for j in 0..want.ncols() {
        for i in 0..want.nrows() {
            num = num.max((got[(i, j)] - want[(i, j)]).abs());
            den = den.max(want[(i, j)].abs());
        }
    }
    num / den
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref` and the book data"]
fn dmd_cylinder_matches_numpy() {
    let vort = load_mat(skeg_lab_examples::data_path("VORTALL.mat"))
        .unwrap()
        .matrix("VORTALL")
        .unwrap();
    let (x, xp) = shift_pair(vort.as_ref());
    let fit = dmd(x.as_ref(), xp.as_ref(), 21).unwrap();

    let sv = reference("ch07_dmd_sv");
    let ours = Mat::from_fn(sv.nrows(), 1, |i, _| fit.singular_values[i]);
    let e = rel_err(&ours, &sv);
    println!("singular values: {e:.2e}");
    assert!(e < 1e-12);

    // Same eigenvalue order as the export: real part, then imaginary part.
    let mut order: Vec<usize> = (0..21).collect();
    order.sort_by(|&a, &b| {
        let (p, q) = (fit.eigenvalues[a], fit.eigenvalues[b]);
        p.re.total_cmp(&q.re).then(p.im.total_cmp(&q.im))
    });
    let eigs = reference("ch07_dmd_eigs");
    let ours = Mat::from_fn(21, 2, |i, j| {
        let l = fit.eigenvalues[order[i]];
        if j == 0 { l.re } else { l.im }
    });
    let e = rel_err(&ours, &eigs);
    println!("eigenvalues: {e:.2e}");
    assert!(e < 1e-10);

    // Scaled modes Φⱼ bⱼ (independent of eigenvector normalization), every 97th row.
    let (want_re, want_im) = (
        reference("ch07_dmd_scaled_re"),
        reference("ch07_dmd_scaled_im"),
    );
    let rows = want_re.nrows();
    let scaled = |part: usize| {
        Mat::from_fn(rows, 21, |i, j| {
            let c = fit.modes[(97 * i, order[j])] * fit.amplitudes[order[j]];
            if part == 0 { c.re } else { c.im }
        })
    };
    let e = rel_err(&scaled(0), &want_re).max(rel_err(&scaled(1), &want_im));
    println!("scaled modes: {e:.2e}");
    assert!(e < 1e-8);
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn sindy_lorenz_matches_notebook() {
    let x_rows = reference("ch07_sindy_x"); // m × 3, as odeint returns it
    let x = x_rows.transpose().to_owned();
    let theta = polynomial_library(x.subcols(0, 5), 3);
    let e = rel_err(&theta, &reference("ch07_sindy_theta"));
    println!("library: {e:.2e}");
    assert!(e < 1e-15);

    let sys = Lorenz::default();
    let mut dx = Mat::zeros(3, x.ncols());
    let mut buf = [0.0; 3];
    for k in 0..x.ncols() {
        sys.rhs(0.0, &[x[(0, k)], x[(1, k)], x[(2, k)]], &[], &mut buf);
        for i in 0..3 {
            dx[(i, k)] = buf[i];
        }
    }
    let model = Sindy::fit(x.as_ref(), dx.as_ref(), 3, 0.025).unwrap();
    let want = reference("ch07_sindy_xi");
    let e = rel_err(&model.xi, &want);
    println!("Xi: {e:.2e}");
    assert!(e < 1e-12);
    // Same sparsity pattern.
    for j in 0..3 {
        for i in 0..want.nrows() {
            assert_eq!(
                model.xi[(i, j)] == 0.0,
                want[(i, j)] == 0.0,
                "pattern at ({i}, {j})"
            );
        }
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn havok_code_7_3_matches_notebook() {
    let x: Vec<f64> = reference_array("ch07_havok_x").1;
    let model = havok(&x, 10, 10, 0.01).unwrap();

    let sv = reference("ch07_havok_sv");
    let ours = Mat::from_fn(sv.nrows(), 1, |i, _| model.singular_values[i]);
    let e = rel_err(&ours, &sv);
    println!("singular values: {e:.2e}");
    assert!(e < 1e-12);

    // Align SVD column signs with NumPy's through the first delay-coordinate sample.
    let v0 = reference_array("ch07_havok_v0").1;
    let d: Vec<f64> = (0..10)
        .map(|i| (model.v[(0, i)] * v0[i]).signum())
        .collect();
    let a = Mat::from_fn(9, 9, |i, j| model.a[(i, j)] * d[i] * d[j]);
    let b = Mat::from_fn(9, 1, |i, _| model.b[(i, 0)] * d[i] * d[9]);
    let (ea, eb) = (
        rel_err(&a, &reference("ch07_havok_a")),
        rel_err(&b, &reference("ch07_havok_b")),
    );
    println!("A: {ea:.2e}, B: {eb:.2e}");
    assert!(ea < 1e-8 && eb < 1e-8);
}
