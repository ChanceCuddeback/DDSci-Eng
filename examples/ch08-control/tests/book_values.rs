//! Numbers printed in the book (Section 8.7). These run with plain `cargo test`.

use skeg_lab::Mat;
use skeg_lab::control::{ctrb, lqe, lqr, obsv};
use skeg_lab::core::linalg::{diag, eigenvalues, rank};
use skeg_lab::dynamics::systems::CartPendulum;

#[test]
fn open_loop_eigenvalues_pendulum_up() {
    let (a, b) = CartPendulum::default().book_linear_model(true);
    let ev = eigenvalues(a.as_ref()).unwrap();
    let book = [-2.4311, -0.2336, 0.0, 2.4648];
    for (l, want) in ev.iter().zip(book) {
        assert!(
            (l.re - want).abs() < 5e-5 && l.im.abs() < 1e-12,
            "{l} vs {want}"
        );
    }
    assert_eq!(
        rank(ctrb(a.as_ref(), b.as_ref()).as_ref(), None).unwrap(),
        4
    );
}

#[test]
fn kalman_gain_pendulum_down() {
    let (a, _) = CartPendulum::default().book_linear_model(false);
    let c = Mat::from_fn(1, 4, |_, j| if j == 0 { 1.0 } else { 0.0 });
    assert_eq!(
        rank(obsv(a.as_ref(), c.as_ref()).as_ref(), None).unwrap(),
        4
    );
    let eye = Mat::identity(4, 4);
    let kf = lqe(
        a.as_ref(),
        eye.as_ref(),
        c.as_ref(),
        eye.as_ref(),
        diag(&[1.0]).as_ref(),
    )
    .unwrap()
    .kf;
    let book = [1.9222, 1.3474, -0.6182, -1.8016];
    for (i, want) in book.iter().enumerate() {
        assert!(
            (kf[(i, 0)] - want).abs() < 5e-5,
            "Kf[{i}] = {} vs {want}",
            kf[(i, 0)]
        );
    }
}

#[test]
fn lqr_gain_on_cart_position_is_sqrt_q_over_r() {
    // x does not appear in the dynamics, so K₁ = −√(Q₁₁/R) exactly.
    let (a, b) = CartPendulum::default().book_linear_model(true);
    let k = lqr(
        a.as_ref(),
        b.as_ref(),
        Mat::identity(4, 4).as_ref(),
        diag(&[1e-4]).as_ref(),
    )
    .unwrap()
    .k;
    assert!((k[(0, 0)] + 100.0).abs() < 1e-8);
}
