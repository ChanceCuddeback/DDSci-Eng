//! Least-absolute-deviation (robust) regression by ADMM (Section 3.5), and the
//! result type shared with [`basis_pursuit`](crate::basis_pursuit).
//!
//! ADMM converges to the optimum but only approaches exact interpolation slowly, so
//! the solver *polishes*: it periodically fits the `n` points nearest the current line
//! exactly and checks an optimality certificate (a dual feasible point). When the
//! certificate holds the returned solution is optimal to rounding, not just to the
//! ADMM tolerance.

use skeg_lab_core::linalg::{pinv, solve};
use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::prox::soft_threshold;

/// Options for the ADMM solver [`l1_regression`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdmmOptions {
    /// Initial penalty parameter `ρ`; it adapts by residual balancing, so the
    /// starting value matters little.
    pub rho: f64,
    /// Relative tolerance on the primal and dual residuals.
    pub rel_tol: f64,
    /// Absolute tolerance on the residuals (per entry, scaled by `√dim`).
    pub abs_tol: f64,
    /// Iteration limit.
    pub max_iter: usize,
    /// Try to finish with an exactly solved, certified support (see module docs).
    pub polish: bool,
    /// Attempt a polish every this many iterations.
    pub polish_every: usize,
}

impl Default for AdmmOptions {
    fn default() -> Self {
        Self {
            rho: 1.0,
            rel_tol: 1e-9,
            abs_tol: 1e-12,
            max_iter: 50_000,
            polish: true,
            polish_every: 25,
        }
    }
}

/// Result of an L1 solve.
#[derive(Clone, Debug, PartialEq)]
pub struct L1Solution {
    /// The minimizer.
    pub x: Vec<f64>,
    /// Solver iterations performed (ADMM steps, interior-point steps, or Newton steps).
    pub iterations: usize,
    /// Whether the residual tolerances were met (or a certificate proved optimality).
    pub converged: bool,
    /// Whether `x` came from a certified polish step: then it is optimal to rounding.
    pub certified: bool,
}

/// Least-absolute-deviation regression `min ‖A x − b‖₁` (Section 3.5): robust to
/// outliers, unlike least squares.
///
/// `A` is `m × n` with `m ≥ n` and full column rank.
///
/// # Errors
///
/// [`Error::Dimension`] if `b.len()` differs from the rows of `A`, or `A` is wide.
pub fn l1_regression(a: MatRef<'_>, b: &[f64], opts: &AdmmOptions) -> Result<L1Solution> {
    let (m, n) = (a.nrows(), a.ncols());
    if b.len() != m {
        return Err(Error::Dimension(format!(
            "A has {m} rows, b has {}",
            b.len()
        )));
    }
    if m < n {
        return Err(Error::Dimension(format!("A must be tall, got {m} × {n}")));
    }
    let ap = pinv(a)?;
    // Start from the least-squares fit.
    let mut x = mul(ap.as_ref(), b);
    let mut z: Vec<f64> = mul(a, &x).iter().zip(b).map(|(ax, bi)| ax - bi).collect();
    let mut u = vec![0.0; m];
    let mut rho = opts.rho;
    let mut certified = None;
    let mut converged = false;
    let mut iterations = 0;
    for it in 1..=opts.max_iter {
        iterations = it;
        let rhs: Vec<f64> = b
            .iter()
            .zip(z.iter().zip(&u))
            .map(|(bi, (zi, ui))| bi + zi - ui)
            .collect();
        x = mul(ap.as_ref(), &rhs);
        let ax = mul(a, &x);
        let z_old = z.clone();
        for (((zi, &axi), &bi), &ui) in z.iter_mut().zip(&ax).zip(b).zip(&u) {
            *zi = soft_threshold(axi - bi + ui, 1.0 / rho);
        }
        let mut r2 = 0.0;
        for (((ui, &axi), &zi), &bi) in u.iter_mut().zip(&ax).zip(&z).zip(b) {
            let ri = axi - zi - bi;
            *ui += ri;
            r2 += ri * ri;
        }
        let r = r2.sqrt();
        let dz: Vec<f64> = z.iter().zip(&z_old).map(|(p, q)| p - q).collect();
        let sd = rho * norm(&mul_t(a, &dz));
        let eps_pri =
            (m as f64).sqrt() * opts.abs_tol + opts.rel_tol * norm(&ax).max(norm(&z)).max(norm(b));
        let eps_dual = (n as f64).sqrt() * opts.abs_tol + opts.rel_tol * rho * norm(&mul_t(a, &u));

        if opts.polish && it % opts.polish_every == 0 {
            if let Some(xp) = polish_lad(a, b, &x) {
                certified = Some(xp);
                converged = true;
                break;
            }
        }
        if r <= eps_pri && sd <= eps_dual {
            converged = true;
            break;
        }
        if r > 10.0 * sd {
            rho *= 2.0;
            for v in &mut u {
                *v /= 2.0;
            }
        } else if sd > 10.0 * r {
            rho /= 2.0;
            for v in &mut u {
                *v *= 2.0;
            }
        }
    }
    if certified.is_none() && opts.polish {
        certified = polish_lad(a, b, &x);
    }
    let cert = certified.is_some();
    Ok(L1Solution {
        x: certified.unwrap_or(x),
        iterations,
        converged: converged || cert,
        certified: cert,
    })
}

/// Exact LAD fit through the `n` points nearest the current fit, if a dual certificate
/// proves it optimal: weights `w` with `Aᵀ w = 0`, `w_i = sign(r_i)` off the fitted
/// points and `|w_i| ≤ 1` on them.
fn polish_lad(a: MatRef<'_>, b: &[f64], x: &[f64]) -> Option<Vec<f64>> {
    let (m, n) = (a.nrows(), a.ncols());
    let res: Vec<f64> = mul(a, x).iter().zip(b).map(|(ax, bi)| ax - bi).collect();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| res[i].abs().total_cmp(&res[j].abs()));
    let (fit, rest) = order.split_at(n);
    let ai = Mat::from_fn(n, n, |r, c| a[(fit[r], c)]);
    let bi = Mat::from_fn(n, 1, |r, _| b[fit[r]]);
    let xp = solve(ai.as_ref(), bi.as_ref());
    let xp: Vec<f64> = (0..n).map(|j| xp[(j, 0)]).collect();
    if xp.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let rp: Vec<f64> = mul(a, &xp).iter().zip(b).map(|(ax, bi)| ax - bi).collect();
    // Off the fitted set, residual signs are the subgradient; they must be nonzero.
    let mut rhs = vec![0.0; n];
    for &i in rest {
        if rp[i] == 0.0 {
            return None;
        }
        for (c, v) in rhs.iter_mut().enumerate() {
            *v -= a[(i, c)] * rp[i].signum();
        }
    }
    // Solve A_Iᵀ w_I = −A_restᵀ sign(r_rest).
    let rhs = Mat::from_fn(n, 1, |c, _| rhs[c]);
    let w = solve(ai.transpose(), rhs.as_ref());
    if (0..n).any(|r| w[(r, 0)].is_nan() || w[(r, 0)].abs() > 1.0 + 1e-9) {
        return None;
    }
    Some(xp)
}

pub(crate) fn mul(a: MatRef<'_>, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.nrows()];
    for (j, &xj) in x.iter().enumerate() {
        if xj != 0.0 {
            for (o, &aij) in out.iter_mut().zip(a.col(j).iter()) {
                *o += aij * xj;
            }
        }
    }
    out
}

pub(crate) fn mul_t(a: MatRef<'_>, y: &[f64]) -> Vec<f64> {
    (0..a.ncols())
        .map(|j| a.col(j).iter().zip(y).map(|(aij, yi)| aij * yi).sum())
        .collect()
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum()
}

pub(crate) fn norm(v: &[f64]) -> f64 {
    norm2(v).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn lad_ignores_an_outlier() {
        // y ≈ 2x + 1 with small wiggles, plus one wild point.
        let xs: Vec<f64> = (0..15).map(f64::from).collect();
        let a = Mat::from_fn(15, 2, |i, j| if j == 0 { xs[i] } else { 1.0 });
        let mut b: Vec<f64> = xs
            .iter()
            .map(|x| 2.0 * x + 1.0 + 0.01 * (3.0 * x).sin())
            .collect();
        b[7] = 100.0;
        let sol = l1_regression(a.as_ref(), &b, &AdmmOptions::default()).unwrap();
        assert!(sol.certified);
        assert_relative_eq!(sol.x[0], 2.0, epsilon = 0.01);
        assert_relative_eq!(sol.x[1], 1.0, epsilon = 0.05);
        // The optimum interpolates exactly n = 2 points.
        let r: Vec<f64> = mul(a.as_ref(), &sol.x)
            .iter()
            .zip(&b)
            .map(|(p, q)| p - q)
            .collect();
        assert_eq!(r.iter().filter(|v| v.abs() < 1e-10).count(), 2);
        // Least squares, by contrast, is dragged by the outlier.
        let ls = mul(pinv(a.as_ref()).unwrap().as_ref(), &b);
        assert!((ls[1] - 1.0).abs() > 3.0);
    }
}
