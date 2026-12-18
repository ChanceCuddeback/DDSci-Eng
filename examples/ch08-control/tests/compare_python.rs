//! Compare dds-control against python-control / `SciPy` (`py/ch08_control_reference.py`).
//! Run `pixi run test-ref` (exports the arrays, then runs ignored tests).

use dds::Mat;
use dds::control::{StateSpace, c2d, gram_obsv, lqe, lqr, place};
use dds::core::C64;
use dds::core::linalg::{diag, relative_error};
use dds::dynamics::systems::CartPendulum;
use dds_examples::reference_array;

fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(name);
    let r = shape[0];
    let c = if shape.len() > 1 { shape[1] } else { 1 };
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

fn assert_close(name: &str, got: &Mat, tol: f64) {
    let want = reference(name);
    assert_eq!(
        (got.nrows(), got.ncols()),
        (want.nrows(), want.ncols()),
        "{name}: shape"
    );
    let err = relative_error(want.as_ref(), got.as_ref());
    println!("{name}: relative error {err:.2e}");
    assert!(err < tol, "{name}: relative error {err:e}");
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn matches_python_control() {
    let cart = CartPendulum::default();
    let (a_up, b_up) = cart.book_linear_model(true);
    let (a_dn, b_dn) = cart.book_linear_model(false);
    let eye = Mat::identity(4, 4);
    let c = Mat::from_fn(1, 4, |_, j| if j == 0 { 1.0 } else { 0.0 });

    let sol = lqr(
        a_up.as_ref(),
        b_up.as_ref(),
        eye.as_ref(),
        diag(&[1e-4]).as_ref(),
    )
    .unwrap();
    assert_close("ch08_lqr_K", &sol.k, 1e-9);
    assert_close("ch08_lqr_S", &sol.s, 1e-9);

    let est = lqe(
        a_dn.as_ref(),
        eye.as_ref(),
        c.as_ref(),
        eye.as_ref(),
        diag(&[1.0]).as_ref(),
    )
    .unwrap();
    assert_close("ch08_lqe_Kf", &est.kf, 1e-9);
    assert_close("ch08_lqe_P", &est.p, 1e-9);

    let poles: Vec<C64> = [-1.0, -2.0, -3.0, -4.0]
        .iter()
        .map(|&p| C64::new(p, 0.0))
        .collect();
    let k_place = place(a_up.as_ref(), b_up.as_ref(), &poles).unwrap();
    assert_close("ch08_place_K", &k_place, 1e-8);

    let ah = a_dn.as_ref().submatrix(1, 1, 3, 3).to_owned();
    let bh = b_dn.as_ref().submatrix(1, 0, 3, 1).to_owned();
    let ch = Mat::from_fn(1, 3, |_, j| if j == 0 { 1.0 } else { 0.0 });
    let wo = gram_obsv(&StateSpace::new(ah, bh, ch, Mat::zeros(1, 1)).unwrap()).unwrap();
    assert_close("ch08_gram_obsv_v", &wo, 1e-9);

    let sys = StateSpace::new(a_dn, b_dn, c, Mat::zeros(1, 1)).unwrap();
    let d = c2d(&sys, 0.01);
    assert_close("ch08_c2d_Ad", &d.a, 1e-12);
    assert_close("ch08_c2d_Bd", &d.b, 1e-12);
}
