//! Robust principal component analysis (Section 3.7): split `X = L + S` into a
//! low-rank `L` and a sparse `S` by principal component pursuit,
//! `min ‖L‖_* + λ‖S‖₁` subject to `L + S = X` (Eq. 3.21).

use skeg_lab_core::linalg::{entries, frobenius_norm};
use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::prox::{shrink, svt};

/// Options for [`rpca`]. `None` fields take the book's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RpcaOptions {
    /// Sparsity weight `λ`; default `1/√max(n₁, n₂)`.
    pub lambda: Option<f64>,
    /// Augmented-Lagrangian penalty `μ`; default `n₁ n₂ / (4 Σ|X_ij|)`.
    pub mu: Option<f64>,
    /// Stop when `‖X − L − S‖_F ≤ tol · ‖X‖_F`.
    pub tol: f64,
    /// Iteration limit.
    pub max_iter: usize,
}

impl Default for RpcaOptions {
    fn default() -> Self {
        Self {
            lambda: None,
            mu: None,
            tol: 1e-7,
            max_iter: 1000,
        }
    }
}

/// Result of [`rpca`].
#[derive(Clone, Debug)]
pub struct Rpca {
    /// Low-rank part `L`.
    pub low_rank: Mat,
    /// Sparse part `S`.
    pub sparse: Mat,
    /// Iterations performed.
    pub iterations: usize,
    /// Whether the residual tolerance was met.
    pub converged: bool,
}

/// Principal component pursuit by the inexact augmented Lagrange multiplier method
/// with fixed `μ`, exactly as the book's `RPCA` function:
///
/// `L ← SVT(X − S + Y/μ, 1/μ)`, `S ← shrink(X − L + Y/μ, λ/μ)`, `Y ← Y + μ(X − L − S)`.
///
/// # Errors
///
/// [`Error::InvalidArgument`] for an empty or all-zero `X`; SVD failures.
pub fn rpca(x: MatRef<'_>, opts: &RpcaOptions) -> Result<Rpca> {
    let (n1, n2) = (x.nrows(), x.ncols());
    let total_abs: f64 = entries(x).map(f64::abs).sum();
    if n1 == 0 || n2 == 0 || total_abs == 0.0 {
        return Err(Error::InvalidArgument("X is empty or all zero".into()));
    }
    let mu = opts.mu.unwrap_or((n1 * n2) as f64 / (4.0 * total_abs));
    let lambda = opts
        .lambda
        .unwrap_or_else(|| 1.0 / (n1.max(n2) as f64).sqrt());
    let thresh = opts.tol * frobenius_norm(x);

    let mut l = Mat::zeros(n1, n2);
    let mut s = Mat::zeros(n1, n2);
    let mut y = Mat::zeros(n1, n2);
    let mut iterations = 0;
    let mut converged = false;
    while iterations < opts.max_iter {
        if frobenius_norm((x - &l - &s).as_ref()) <= thresh {
            converged = true;
            break;
        }
        let ymu = &y * skeg_lab_core::faer::Scale(1.0 / mu);
        l = svt((x - &s + &ymu).as_ref(), 1.0 / mu)?;
        s = shrink((x - &l + &ymu).as_ref(), lambda / mu);
        y += (x - &l - &s) * skeg_lab_core::faer::Scale(mu);
        iterations += 1;
    }
    if !converged {
        converged = frobenius_norm((x - &l - &s).as_ref()) <= thresh;
    }
    Ok(Rpca {
        low_rank: l,
        sparse: s,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_lab_decomp::Svd;

    #[test]
    fn separates_low_rank_from_sparse_corruption() {
        // Rank-3 matrix (rank 1 + rank 2) plus a few large spikes.
        let (n1, n2) = (40, 30);
        let l0 = Mat::from_fn(n1, n2, |i, j| {
            (i as f64 * 0.3).sin() * (j as f64 * 0.2).cos()
                + 0.5 * ((i + 2 * j) as f64 * 0.05).cos()
        });
        let mut s0 = Mat::zeros(n1, n2);
        for k in 0..25 {
            s0[((k * 7) % n1, (k * 11) % n2)] = if k % 2 == 0 { 5.0 } else { -4.0 };
        }
        let x = &l0 + &s0;
        let out = rpca(x.as_ref(), &RpcaOptions::default()).unwrap();
        assert!(out.converged);
        let rel = |a: &Mat, b: &Mat| frobenius_norm((a - b).as_ref()) / frobenius_norm(b.as_ref());
        assert!(
            rel(&out.low_rank, &l0) < 1e-4,
            "L error {}",
            rel(&out.low_rank, &l0)
        );
        assert!(rel(&out.sparse, &s0) < 1e-4);
        let sv = Svd::new(out.low_rank.as_ref()).unwrap().s;
        assert!(sv[3] / sv[0] < 1e-6, "recovered L should be rank 3");
    }
}
