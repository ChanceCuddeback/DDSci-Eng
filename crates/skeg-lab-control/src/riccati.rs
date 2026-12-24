//! Continuous algebraic Riccati equation, LQR and Kalman filter (LQE) design.

use skeg_lab_core::linalg::{inv, solve, solve_lstsq};
use skeg_lab_core::{C64, Error, Mat, MatRef, Result};

use crate::sign::sign;

/// Stabilizing solution `X = Xᵀ ≥ 0` of the continuous algebraic Riccati equation
///
/// `AᵀX + XA − XBR⁻¹BᵀX + Q = 0`.
///
/// Requires `(A, B)` stabilizable, `(A, Q^½)` detectable, `R > 0`.
pub fn care(a: MatRef<'_>, b: MatRef<'_>, q: MatRef<'_>, r: MatRef<'_>) -> Result<Mat> {
    let n = a.nrows();
    check_square("A", a)?;
    check_dims("B", b, n, b.ncols())?;
    check_dims("Q", q, n, n)?;
    check_dims("R", r, b.ncols(), b.ncols())?;

    // Hamiltonian H = [A, -G; -Q, -Aᵀ] with G = B R⁻¹ Bᵀ. Its stable invariant
    // subspace is span [I; X], so (sign(H) + I) [I; X] = 0.
    let g = b * inv(r) * b.transpose();
    let h = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => a[(i, j)],
        (true, false) => -g[(i, j - n)],
        (false, true) => -q[(i - n, j)],
        (false, false) => -a[(j - n, i - n)],
    });
    let w = sign(h.as_ref())?;

    // Solve [W12; W22 + I] X = -[W11 + I; W21] in the least-squares sense.
    let lhs = Mat::from_fn(2 * n, n, |i, j| {
        w[(i, j + n)] + if i == j + n { 1.0 } else { 0.0 }
    });
    let rhs = Mat::from_fn(2 * n, n, |i, j| {
        -(w[(i, j)] + if i == j { 1.0 } else { 0.0 })
    });
    let x = solve_lstsq(lhs.as_ref(), rhs.as_ref());
    let x = Mat::from_fn(n, n, |i, j| 0.5 * (x[(i, j)] + x[(j, i)]));

    // Guard against silently returning garbage for ill-posed problems.
    let res = a.transpose() * &x + &x * a - &x * &g * &x + q;
    let scale = (a.transpose() * &x).norm_l2() + q.norm_l2() + (&x * &g * &x).norm_l2();
    let res_norm = res.norm_l2();
    if res_norm.is_nan() || res_norm > 1e-8 * scale.max(1.0) {
        return Err(Error::InvalidArgument(format!(
            "Riccati residual too large ({res_norm:.2e}); is (A, B) stabilizable?"
        )));
    }
    Ok(x)
}

/// Result of [`lqr`].
#[derive(Clone, Debug)]
pub struct Lqr {
    /// Optimal gain for `u = −Kx`.
    pub k: Mat,
    /// Riccati solution (the optimal cost is `x₀ᵀ S x₀`).
    pub s: Mat,
    /// Closed-loop eigenvalues, `eig(A − BK)`.
    pub poles: Vec<C64>,
}

/// Linear quadratic regulator: minimizes `∫ xᵀQx + uᵀRu dt` for `ẋ = Ax + Bu`
/// with `u = −Kx`, `K = R⁻¹BᵀS` (MATLAB's `[K, S, E] = lqr(A, B, Q, R)`).
pub fn lqr(a: MatRef<'_>, b: MatRef<'_>, q: MatRef<'_>, r: MatRef<'_>) -> Result<Lqr> {
    let s = care(a, b, q, r)?;
    let k = solve(r, (b.transpose() * &s).as_ref());
    let poles = (a - b * &k).eigenvalues()?;
    Ok(Lqr { k, s, poles })
}

/// Result of [`lqe`].
#[derive(Clone, Debug)]
pub struct Lqe {
    /// Kalman gain `Kf` for `x̂̇ = Ax̂ + Bu + Kf (y − Cx̂)`.
    pub kf: Mat,
    /// Steady-state error covariance.
    pub p: Mat,
    /// Estimator eigenvalues, `eig(A − Kf C)`.
    pub poles: Vec<C64>,
}

/// Steady-state Kalman filter for `ẋ = Ax + Bu + G w_d`, `y = Cx + w_n` with
/// disturbance covariance `V_d` and noise covariance `V_n`
/// (MATLAB's `[Kf, P, E] = lqe(A, G, C, Vd, Vn)`).
///
/// Uses LQR duality: `Kf = (lqr(Aᵀ, Cᵀ, G V_d Gᵀ, V_n).K)ᵀ`.
pub fn lqe(
    a: MatRef<'_>,
    g: MatRef<'_>,
    c: MatRef<'_>,
    vd: MatRef<'_>,
    vn: MatRef<'_>,
) -> Result<Lqe> {
    let qd = g * vd * g.transpose();
    let p = care(a.transpose(), c.transpose(), qd.as_ref(), vn)?;
    let kf = solve(vn, (c * &p).as_ref()).transpose().to_owned();
    let poles = (a - &kf * c).eigenvalues()?;
    Ok(Lqe { kf, p, poles })
}

fn check_square(name: &str, m: MatRef<'_>) -> Result<()> {
    check_dims(name, m, m.nrows(), m.nrows())
}

fn check_dims(name: &str, m: MatRef<'_>, rows: usize, cols: usize) -> Result<()> {
    if m.nrows() == rows && m.ncols() == cols {
        Ok(())
    } else {
        Err(Error::Dimension(format!(
            "{name} is {}x{}, expected {rows}x{cols}",
            m.nrows(),
            m.ncols()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_lab_core::linalg::diag;

    #[test]
    fn scalar_riccati() {
        // a x + x a - x² b²/r + q = 0 → x = r(a + √(a² + b²q/r))/b².
        let (a, b, q, r) = (0.7, 2.0, 3.0, 0.5);
        let x = care(
            diag(&[a]).as_ref(),
            diag(&[b]).as_ref(),
            diag(&[q]).as_ref(),
            diag(&[r]).as_ref(),
        )
        .unwrap();
        let expected = r * (a + (a * a + b * b * q / r).sqrt()) / (b * b);
        assert!((x[(0, 0)] - expected).abs() < 1e-12);
    }

    #[test]
    fn double_integrator_lqr() {
        // Known closed form for Q = I, R = 1: K = [1, √3].
        let a = Mat::from_fn(2, 2, |i, j| if i == 0 && j == 1 { 1.0 } else { 0.0 });
        let b = Mat::from_fn(2, 1, |i, _| if i == 1 { 1.0 } else { 0.0 });
        let sol = lqr(
            a.as_ref(),
            b.as_ref(),
            Mat::identity(2, 2).as_ref(),
            diag(&[1.0]).as_ref(),
        )
        .unwrap();
        assert!((sol.k[(0, 0)] - 1.0).abs() < 1e-12);
        assert!((sol.k[(0, 1)] - 3f64.sqrt()).abs() < 1e-12);
        assert!(sol.poles.iter().all(|p| p.re < 0.0));
    }

    #[test]
    fn uncontrollable_unstable_mode_is_rejected() {
        // Unstable mode at +1 that B cannot reach.
        let a = diag(&[1.0, -1.0]);
        let b = Mat::from_fn(2, 1, |i, _| if i == 1 { 1.0 } else { 0.0 });
        let r = care(
            a.as_ref(),
            b.as_ref(),
            Mat::identity(2, 2).as_ref(),
            diag(&[1.0]).as_ref(),
        );
        assert!(r.is_err());
    }
}
