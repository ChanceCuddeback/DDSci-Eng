//! Linearization of nonlinear dynamics about an operating point.

use skeg_lab_core::Mat;

use crate::Dynamics;

/// Jacobians `A = ∂f/∂x`, `B = ∂f/∂u` at `(x0, u0)` by central differences, so that
/// `δẋ ≈ A δx + B δu` near the operating point (normally a fixed point).
///
/// # Panics
///
/// If `x0` or `u0` does not match the system's state or input dimension.
pub fn linearize<D: Dynamics + ?Sized>(sys: &D, x0: &[f64], u0: &[f64]) -> (Mat, Mat) {
    let (n, q) = (sys.state_dim(), sys.input_dim());
    assert_eq!(x0.len(), n, "x0 has wrong dimension");
    assert_eq!(u0.len(), q, "u0 has wrong dimension");
    let f = |x: &[f64], u: &[f64]| {
        let mut dx = vec![0.0; n];
        sys.rhs(0.0, x, u, &mut dx);
        dx
    };
    // Step ~ cbrt(eps) balances truncation and rounding error for central differences.
    let step = |v: f64| 6e-6 * v.abs().max(1.0);

    let mut a = Mat::zeros(n, n);
    for j in 0..n {
        let h = step(x0[j]);
        let (mut xp, mut xm) = (x0.to_vec(), x0.to_vec());
        xp[j] += h;
        xm[j] -= h;
        let (fp, fm) = (f(&xp, u0), f(&xm, u0));
        for i in 0..n {
            a[(i, j)] = (fp[i] - fm[i]) / (2.0 * h);
        }
    }
    let mut b = Mat::zeros(n, q);
    for j in 0..q {
        let h = step(u0[j]);
        let (mut up, mut um) = (u0.to_vec(), u0.to_vec());
        up[j] += h;
        um[j] -= h;
        let (fp, fm) = (f(x0, &up), f(x0, &um));
        for i in 0..n {
            b[(i, j)] = (fp[i] - fm[i]) / (2.0 * h);
        }
    }
    (a, b)
}
