//! Compare skeg-lab-control against python-control / `SciPy` (`py/ch08_control_reference.py`).
//! Run `pixi run test-ref` (exports the arrays, then runs ignored tests).

use skeg_lab::Mat;
use skeg_lab::control::{StateSpace, c2d, gram_obsv, lqe, lqr, place};
use skeg_lab::core::C64;
use skeg_lab::core::linalg::{diag, relative_error};
use skeg_lab::dynamics::systems::CartPendulum;
use skeg_lab_examples::reference_array;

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
    // Relative error, or absolute error against an all-zero reference.
    let err = if want.norm_l2() == 0.0 {
        got.norm_l2()
    } else {
        relative_error(want.as_ref(), got.as_ref())
    };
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

/// Reference vector as a plain `Vec`.
fn reference_vec(name: &str) -> Vec<f64> {
    reference_array(name).1
}

fn assert_slice_close(name: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(
        got.len(),
        want.len(),
        "{name}: length ({got:?} vs {want:?})"
    );
    let err = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
        .fold(0.0, f64::max);
    println!("{name}: max relative error {err:.2e}");
    assert!(err < tol, "{name}: {got:?} vs {want:?}");
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn frequency_domain_matches_python_control() {
    use skeg_lab::control::{TransferFunction, bode, hinf_norm, margins};
    use skeg_lab::core::grid::logspace;

    let s = TransferFunction::s();

    // ss2tf / tf2ss.
    let sys = StateSpace::new(
        Mat::from_fn(2, 2, |i, j| [[0.0, 1.0], [-2.0, -1.0]][i][j]),
        Mat::from_fn(2, 1, |i, _| [0.0, 1.0][i]),
        Mat::from_fn(1, 2, |_, j| [1.0, 0.0][j]),
        Mat::zeros(1, 1),
    )
    .unwrap();
    let g = TransferFunction::from_ss(&sys).unwrap();
    assert_slice_close(
        "ss2tf num",
        g.num(),
        &reference_vec("ch08_freq_ss2tf_num"),
        1e-12,
    );
    assert_slice_close(
        "ss2tf den",
        g.den(),
        &reference_vec("ch08_freq_ss2tf_den"),
        1e-12,
    );
    for (name, tf) in [
        (
            "spring",
            TransferFunction::new(&[1.0], &[1.0, 1.0, 2.0]).unwrap(),
        ),
        (
            "feedthrough",
            TransferFunction::new(&[2.0, 3.0, -1.0], &[1.0, 4.0, 5.0]).unwrap(),
        ),
    ] {
        let r = tf.to_ss().unwrap();
        for (part, m) in [("A", &r.a), ("B", &r.b), ("C", &r.c), ("D", &r.d)] {
            assert_close(&format!("ch08_freq_tf2ss_{name}_{part}"), m, 1e-14);
        }
    }

    // Bode data.
    let w = reference_vec("ch08_freq_bode_w");
    assert_slice_close("bode ω", &w, &logspace(-1.0, 2.0, 50), 1e-14);
    let b = bode(&g, &w);
    assert_slice_close(
        "bode |G|",
        &b.magnitude,
        &reference_vec("ch08_freq_bode_mag"),
        1e-12,
    );
    assert_slice_close(
        "bode ∠G",
        &b.phase_deg,
        &reference_vec("ch08_freq_bode_phase_deg"),
        1e-10,
    );

    // Margins: python-control gives [gm, pm, sm, w_pc, w_gc, w_sm].
    let loops = [
        ("cubic", 4.0 / ((&s + 1.0) * (&s + 1.0) * (&s + 1.0))),
        ("third_order", 1.0 / (&s * (&s + 1.0) * (0.5 * &s + 1.0))),
        ("rhp_zero", (2.0 - &s) / ((&s + 1.0) * (&s + 3.0))),
    ];
    let grid = logspace(-3.0, 3.0, 3000);
    for (name, l) in &loops {
        let want = reference_vec(&format!("ch08_freq_margins_{name}"));
        let m = margins(l, &grid);
        let gm = m.gain_margin().expect("phase crossover");
        let got = [gm.value, m.stability.value, gm.omega, m.stability.omega];
        let expect = [want[0], want[2], want[3], want[5]];
        // The stability-margin frequency sits at a flat minimum, so it is only
        // determined to about sqrt(machine epsilon).
        assert_slice_close(
            &format!("margins {name} (gm, sm, w_pc)"),
            &got[..3],
            &expect[..3],
            1e-8,
        );
        assert_slice_close(
            &format!("margins {name} w_sm"),
            &got[3..],
            &expect[3..],
            1e-6,
        );
        match m.phase_margin() {
            Some(pm) => assert_slice_close(
                &format!("margins {name} (pm, w_gc)"),
                &[pm.value, pm.omega],
                &[want[1], want[4]],
                1e-8,
            ),
            None => assert!(
                want[1].is_infinite(),
                "{name}: python found a gain crossover"
            ),
        }
    }

    // H∞ norms (python-control uses SLICOT AB13DD).
    let spring = TransferFunction::new(&[1.0], &[1.0, 1.0, 2.0]).unwrap();
    let feed = TransferFunction::new(&[1.0, 2.0], &[1.0, 1.0]).unwrap();
    for (name, model) in [
        ("spring", spring.to_ss().unwrap()),
        ("feedthrough", feed.to_ss().unwrap()),
    ] {
        let got = hinf_norm(&model).unwrap();
        assert_slice_close(
            &format!("hinf {name}"),
            &[got],
            &reference_vec(&format!("ch08_freq_hinf_{name}")),
            1e-8,
        );
    }
    let cart = CartPendulum::default();
    let (a, b) = cart.book_linear_model(true);
    let k = lqr(
        a.as_ref(),
        b.as_ref(),
        Mat::identity(4, 4).as_ref(),
        diag(&[1e-4]).as_ref(),
    )
    .unwrap()
    .k;
    let cl = StateSpace::full_state(&a - &b * &k, b).unwrap();
    assert_slice_close(
        "hinf LQR closed loop (MIMO)",
        &[hinf_norm(&cl).unwrap()],
        &reference_vec("ch08_freq_hinf_lqr_closed_loop"),
        1e-8,
    );
}
