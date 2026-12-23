//! Lyapunov equations and Gramians, continuous and discrete time.

use faer::Scale;
use skeg_lab_core::linalg::{inv, log_abs_det};
use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::StateSpace;

/// Solve `AX + XAᵀ + Q = 0` for stable `A` (all eigenvalues in the open left half-plane).
///
/// Sign-function iteration on `[A, Q; 0, −Aᵀ]`, whose sign is `[−I, 2X; 0, I]`.
pub fn lyap(a: MatRef<'_>, q: MatRef<'_>) -> Result<Mat> {
    let n = a.nrows();
    if a.ncols() != n || q.nrows() != n || q.ncols() != n {
        return Err(Error::Dimension(
            "lyap: A and Q must be square and the same size".into(),
        ));
    }
    if a.eigenvalues()?.iter().any(|l| l.re >= 0.0) {
        return Err(Error::InvalidArgument("lyap: A must be stable".into()));
    }
    let mut ak = a.to_owned();
    let mut qk = q.to_owned();
    for _ in 0..100 {
        let ai = inv(ak.as_ref());
        let c = (-log_abs_det(ak.as_ref()) / n as f64).exp();
        let a_next = (&ak * Scale(c) + &ai * Scale(1.0 / c)) * Scale(0.5);
        let q_next = (&qk * Scale(c) + &ai * &qk * ai.transpose() * Scale(1.0 / c)) * Scale(0.5);
        let done = (&a_next - &ak).norm_l2() <= 1e-13 * a_next.norm_l2();
        ak = a_next;
        qk = q_next;
        if done {
            let x = &qk * Scale(0.5);
            return Ok(Mat::from_fn(n, n, |i, j| 0.5 * (x[(i, j)] + x[(j, i)])));
        }
    }
    Err(Error::NoConvergence(
        "lyap: iteration did not converge".into(),
    ))
}

/// Solve the discrete Lyapunov (Stein) equation `A X Aᵀ − X + Q = 0` for
/// Schur-stable `A` (all eigenvalues inside the unit circle), like MATLAB's
/// `dlyap`.
///
/// The solution is the series `X = Σₖ Aᵏ Q (Aᵀ)ᵏ`, summed by Smith's doubling
/// iteration `X ← X + Aₖ X Aₖᵀ`, `Aₖ₊₁ = Aₖ²`: after `k` steps it holds `2ᵏ`
/// terms, so a spectral radius `ρ` needs about `log₂(36 / −ln ρ)` steps.
///
/// # Errors
///
/// [`Error::Dimension`] for mismatched sizes, [`Error::InvalidArgument`] if `A`
/// is not Schur stable, [`Error::NoConvergence`] if the series has not settled
/// after 64 doublings (`ρ` within about `10⁻¹⁷` of one).
pub fn dlyap(a: MatRef<'_>, q: MatRef<'_>) -> Result<Mat> {
    let n = a.nrows();
    if a.ncols() != n || q.nrows() != n || q.ncols() != n {
        return Err(Error::Dimension(
            "dlyap: A and Q must be square and the same size".into(),
        ));
    }
    if a.eigenvalues()?.iter().any(|l| l.norm() >= 1.0) {
        return Err(Error::InvalidArgument(
            "dlyap: A must have all eigenvalues inside the unit circle".into(),
        ));
    }
    let mut ak = a.to_owned();
    let mut x = q.to_owned();
    for _ in 0..64 {
        let step = &ak * &x * ak.transpose();
        x += &step;
        if step.norm_l2() <= 1e-16 * x.norm_l2() {
            return Ok(Mat::from_fn(n, n, |i, j| 0.5 * (x[(i, j)] + x[(j, i)])));
        }
        ak = &ak * &ak;
    }
    Err(Error::NoConvergence(
        "dlyap: doubling iteration did not converge".into(),
    ))
}

/// Controllability Gramian `W_c = ∫ e^{Aτ} B Bᵀ e^{Aᵀτ} dτ`, from `A W_c + W_c Aᵀ + BBᵀ = 0`.
pub fn gram_ctrb(sys: &StateSpace) -> Result<Mat> {
    lyap(sys.a.as_ref(), (&sys.b * sys.b.transpose()).as_ref())
}

/// Observability Gramian `W_o = ∫ e^{Aᵀτ} Cᵀ C e^{Aτ} dτ`, from `Aᵀ W_o + W_o A + CᵀC = 0`.
pub fn gram_obsv(sys: &StateSpace) -> Result<Mat> {
    lyap(sys.a.transpose(), (sys.c.transpose() * &sys.c).as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_lab_core::linalg::relative_error;

    #[test]
    fn residual_is_zero() {
        let a = Mat::from_fn(3, 3, |i, j| {
            if i == j {
                -1.0 - i as f64
            } else {
                0.3 * (i as f64 - j as f64)
            }
        });
        let q = Mat::from_fn(3, 3, |i, j| if i == j { 2.0 } else { 0.5 });
        let x = lyap(a.as_ref(), q.as_ref()).unwrap();
        let res = &a * &x + &x * a.transpose() + &q;
        assert!(res.norm_l2() < 1e-12 * q.norm_l2());
        assert!(relative_error(x.as_ref(), x.transpose()) < 1e-14);
    }

    #[test]
    fn discrete_residual_and_series() {
        let a = Mat::from_fn(3, 3, |i, j| {
            [[0.9, 0.2, 0.0], [-0.1, 0.7, 0.3], [0.0, 0.0, -0.5]][i][j]
        });
        let q = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.2 });
        let x = dlyap(a.as_ref(), q.as_ref()).unwrap();
        let res = &a * &x * a.transpose() - &x + &q;
        assert!(res.norm_l2() < 1e-13 * x.norm_l2());
        // Compare with the first terms of the defining series.
        let mut sum = Mat::zeros(3, 3);
        let mut term = q.clone();
        for _ in 0..2000 {
            sum += &term;
            term = &a * &term * a.transpose();
        }
        assert!(relative_error(x.as_ref(), sum.as_ref()) < 1e-13);
        assert!(dlyap(Mat::identity(2, 2).as_ref(), q.submatrix(0, 0, 2, 2)).is_err());
    }

    #[test]
    fn rejects_unstable() {
        let a = Mat::identity(2, 2);
        assert!(lyap(a.as_ref(), a.as_ref()).is_err());
    }
}
