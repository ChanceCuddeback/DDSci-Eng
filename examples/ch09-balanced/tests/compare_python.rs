//! Compare the Chapter 9 implementations with python-control / SLICOT and the
//! notebooks' own BPOD, ERA and OKID (`py/ch09_reference.py`).
//! Run `pixi run test-ref` (exports the arrays, then runs ignored tests).

use skeg_lab::Mat;
use skeg_lab::control::bpod;
use skeg_lab::sysid::{era, okid};
use skeg_lab_examples::reference_array;

use ch09_balanced::load_test_system;

/// A 2-D reference array as a `Mat`.
fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(name);
    let r = shape[0];
    let c = shape.get(1).copied().unwrap_or(1);
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

/// Markov parameters as rows `[h₀₀, h₀₁, …, h_{p−1,q−1}]` (the export layout).
fn as_rows(h: &[Mat]) -> Mat {
    let (p, q) = (h[0].nrows(), h[0].ncols());
    Mat::from_fn(h.len(), p * q, |k, c| h[k][(c / q, c % q)])
}

/// `max |got − want| / max |want|`.
fn assert_close(name: &str, got: &Mat, want: &Mat, tol: f64) {
    assert_eq!(
        (got.nrows(), got.ncols()),
        (want.nrows(), want.ncols()),
        "{name}: shape"
    );
    let scale = want.as_ref().norm_max();
    let err = (got - want).norm_max() / scale;
    println!("{name}: max relative error {err:.2e}");
    assert!(err < tol, "{name}: error {err:e}");
}

fn column(v: &[f64]) -> Mat {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

#[test]
#[ignore = "needs `pixi run export-ref` and the book's DATA submodule"]
fn chapter9_matches_python() {
    let sys = load_test_system("testSys_ABCD.mat").unwrap();
    let r = 10;

    // Hankel singular values against SciPy's eig(Wc Wo), which squares them and
    // so resolves only σ > √eps σ₁, and SLICOT AB09AD (square-root method, like
    // ours) down to 1e-9 σ₁.
    let hsv = sys.hsvd().unwrap();
    for (name, cutoff) in [("ch09_hsv_testsys", 1e-6), ("ch09_hsv_slicot", 1e-9)] {
        let k = hsv.iter().take_while(|&&s| s > cutoff * hsv[0]).count();
        let want = reference(name);
        let want = want.as_ref().subrows(0, k).to_owned();
        assert_close(
            &format!("{name} (first {k})"),
            &column(&hsv[..k]),
            &want,
            1e-8,
        );
    }

    // Reduced models, compared through their impulse responses.
    let (bt, _) = sys.balred(r).unwrap();
    assert_close(
        "balanced truncation vs SLICOT",
        &as_rows(&bt.markov(60)),
        &reference("ch09_markov_bt"),
        1e-8,
    );
    let bp = bpod(&sys, r, 5 * r + 1).unwrap();
    assert_close(
        "BPOD vs notebook",
        &as_rows(&bp.model.markov(60)),
        &reference("ch09_markov_bpod"),
        1e-8,
    );
    assert_close(
        "BPOD singular values",
        &column(&bp.hsv[..r]),
        &reference("ch09_bpod_hsv").as_ref().subrows(0, r).to_owned(),
        1e-10,
    );

    let h = sys.markov(5 * r + 2);
    let id = era(&h, 25, 25, r, 1.0).unwrap();
    assert_close(
        "ERA vs notebook",
        &as_rows(&id.model.markov(60)),
        &reference("ch09_markov_era"),
        1e-8,
    );
    assert_close(
        "ERA singular values",
        &column(&id.hsv[..r]),
        &reference("ch09_era_hsv").as_ref().subrows(0, r).to_owned(),
        1e-10,
    );

    // OKID on the same random-input data.
    let u = reference("ch09_okid_u");
    let y = reference("ch09_okid_y");
    let h_okid = okid(y.as_ref(), u.as_ref(), 5 * r, 1e-3).unwrap();
    assert_close(
        "OKID vs notebook (Eq. 9.55 loop)",
        &as_rows(&h_okid),
        &reference("ch09_markov_okid"),
        1e-8,
    );
}
