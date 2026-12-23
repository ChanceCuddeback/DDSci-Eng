//! Matrix sign function iteration shared by the Riccati and Lyapunov solvers.

use faer::Scale;
use skeg_lab_core::linalg::{inv, log_abs_det};
use skeg_lab_core::{Error, Mat, MatRef, Result};

const MAX_ITERS: usize = 100;
const TOL: f64 = 1e-13;

/// `sign(Z)` by scaled Newton iteration. Fails if `Z` has eigenvalues on (or
/// numerically near) the imaginary axis, where the sign function is undefined.
pub(crate) fn sign(z0: MatRef<'_>) -> Result<Mat> {
    let n = z0.nrows() as f64;
    let mut z = z0.to_owned();
    for _ in 0..MAX_ITERS {
        let zi = inv(z.as_ref());
        // Determinant scaling c = |det Z|^(-1/n) speeds up the early iterations.
        let c = (-log_abs_det(z.as_ref()) / n).exp();
        if !c.is_finite() || zi.as_ref().norm_l2().is_nan() {
            return Err(Error::NoConvergence(
                "matrix sign iteration hit a singular matrix (eigenvalue on the imaginary axis?)"
                    .into(),
            ));
        }
        let next = (&z * Scale(c) + &zi * Scale(1.0 / c)) * Scale(0.5);
        let delta = (&next - &z).norm_l2();
        let scale = next.norm_l2();
        z = next;
        if delta <= TOL * scale {
            return Ok(z);
        }
    }
    Err(Error::NoConvergence(
        "matrix sign iteration did not converge (eigenvalues near the imaginary axis?)".into(),
    ))
}
