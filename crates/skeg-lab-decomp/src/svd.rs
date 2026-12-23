//! Thin SVD `X = U Σ Vᵀ` with helpers for truncation and low-rank approximation.

use skeg_lab_core::faer::linalg::matmul::matmul;
use skeg_lab_core::faer::{Accum, Par};
use skeg_lab_core::{Mat, MatRef, Result};

/// Thin singular value decomposition. Singular values are sorted in descending order.
#[derive(Clone, Debug)]
pub struct Svd {
    /// Left singular vectors, `n × k`.
    pub u: Mat,
    /// Singular values, length `k`, descending.
    pub s: Vec<f64>,
    /// Right singular vectors, `m × k` (columns of `V`, not `Vᵀ`).
    pub v: Mat,
}

impl Svd {
    /// Compute the thin (economy) SVD of `x`.
    pub fn new(x: MatRef<'_>) -> Result<Self> {
        let svd = x.thin_svd()?;
        let s = svd.S().column_vector().iter().copied().collect();
        Ok(Self {
            u: svd.U().to_owned(),
            s,
            v: svd.V().to_owned(),
        })
    }

    /// Thin SVD of a very tall or very wide matrix through an unblocked Householder QR
    /// of its long dimension, followed by the SVD of the small triangular factor.
    ///
    /// faer's own QR and SVD (0.24) treat Householder reflections that are tiny
    /// relative to the matrix norm as exactly zero, which loses singular values more
    /// than about twelve orders of magnitude below the largest when the long dimension
    /// is large (for the 100 × 200 000 Hankel matrix of HAVOK, `σ₁₅/σ₁ ≈ 3·10⁻¹³`
    /// came out four times too large). This path keeps every reflection, as LAPACK
    /// does, and agrees with NumPy there. It costs `O(m n²)` like any thin SVD.
    pub fn new_via_qr(x: MatRef<'_>) -> Result<Self> {
        let wide = x.ncols() > x.nrows();
        let a = if wide { x.transpose() } else { x };
        let qr = HouseholderQr::new(a);
        let small = Self::new(qr.r.as_ref())?;
        let qu = qr.apply_q(small.u.as_ref());
        Ok(if wide {
            Self {
                u: small.v,
                s: small.s,
                v: qu,
            }
        } else {
            Self {
                u: qu,
                s: small.s,
                v: small.v,
            }
        })
    }

    /// Number of singular triplets held.
    pub fn len(&self) -> usize {
        self.s.len()
    }

    /// Whether no singular triplets are held (an empty input matrix).
    pub fn is_empty(&self) -> bool {
        self.s.is_empty()
    }

    /// Copy of the leading `r` singular triplets.
    #[must_use]
    pub fn truncate(&self, r: usize) -> Self {
        let r = r.min(self.len());
        Self {
            u: self.u.as_ref().subcols(0, r).to_owned(),
            s: self.s[..r].to_vec(),
            v: self.v.as_ref().subcols(0, r).to_owned(),
        }
    }

    /// Rank-`r` approximation `Ũ Σ̃ Ṽᵀ` (the optimal one, by Eckart–Young).
    pub fn reconstruct(&self, r: usize) -> Mat {
        let r = r.min(self.len());
        let u_sigma = Mat::from_fn(self.u.nrows(), r, |i, j| self.u[(i, j)] * self.s[j]);
        u_sigma * self.v.as_ref().subcols(0, r).transpose()
    }

    /// Fraction of total `Σσᵢ` captured by the first `k+1` singular values,
    /// matching the "cumulative sum" plot in the book.
    pub fn cumulative_energy(&self) -> Vec<f64> {
        cumulative_fraction(self.s.iter().copied())
    }

    /// Fraction of variance `Σσᵢ²` captured by the first `k+1` singular values.
    pub fn cumulative_variance(&self) -> Vec<f64> {
        cumulative_fraction(self.s.iter().map(|s| s * s))
    }

    /// Smallest rank whose cumulative variance reaches `fraction` (e.g. `0.99`).
    pub fn rank_for_variance(&self, fraction: f64) -> usize {
        self.cumulative_variance()
            .iter()
            .position(|&c| c >= fraction)
            .map_or(self.len(), |i| i + 1)
    }
}

/// Unblocked Householder QR `A = Q R` of a tall matrix (`m ≥ n`), keeping every
/// reflection however small. Each reflection is applied as a rank-one update with
/// faer's matrix products, so the work vectorizes.
struct HouseholderQr {
    /// Householder vectors in the columns (entries above the diagonal are zero).
    v: Mat,
    /// `τ_k = 2 / ‖v_k‖²` (zero for an exactly-zero column).
    tau: Vec<f64>,
    /// The `n × n` upper-triangular factor.
    r: Mat,
}

impl HouseholderQr {
    fn new(a: MatRef<'_>) -> Self {
        let (m, n) = (a.nrows(), a.ncols());
        assert!(m >= n, "HouseholderQr needs a tall matrix");
        let mut w = a.to_owned();
        let mut r = Mat::zeros(n, n);
        let mut tau = vec![0.0; n];
        for k in 0..n {
            let (mut head, mut rest) = w.as_mut().subrows_mut(k, m - k).split_at_col_mut(k + 1);
            let mut x = head.as_mut().col_mut(k);
            let norm = x.norm_l2();
            let alpha = if x[0] > 0.0 { -norm } else { norm };
            x[0] -= alpha;
            let vnorm2 = x.squared_norm_l2();
            if vnorm2 > 0.0 && rest.ncols() > 0 {
                tau[k] = 2.0 / vnorm2;
                let x = x.as_ref();
                // rest −= τ x (xᵀ rest)
                let s = x.transpose() * rest.as_ref();
                matmul(
                    rest.as_mut(),
                    Accum::Add,
                    x.as_mat().as_dyn(),
                    s.as_mat().as_dyn(),
                    -tau[k],
                    Par::Seq,
                );
            } else if vnorm2 > 0.0 {
                tau[k] = 2.0 / vnorm2;
            }
            r[(k, k)] = alpha;
            for j in 0..rest.ncols() {
                r[(k, k + 1 + j)] = rest[(0, j)];
            }
        }
        for k in 0..n {
            w.col_mut(k).subrows_mut(0, k).fill(0.0);
        }
        Self { v: w, tau, r }
    }

    /// `Q [Y; 0]` for an `n × p` matrix `Y`: the thin `m × p` result.
    fn apply_q(&self, y: MatRef<'_>) -> Mat {
        let (m, n) = (self.v.nrows(), self.v.ncols());
        let mut z = Mat::zeros(m, y.ncols());
        z.as_mut().subrows_mut(0, n).copy_from(y);
        for k in (0..n).rev() {
            if self.tau[k] == 0.0 {
                continue;
            }
            let v = self.v.col(k).subrows(k, m - k);
            let mut zk = z.as_mut().subrows_mut(k, m - k);
            let s = v.transpose() * zk.as_ref();
            matmul(
                zk.as_mut(),
                Accum::Add,
                v.as_mat().as_dyn(),
                s.as_mat().as_dyn(),
                -self.tau[k],
                Par::Seq,
            );
        }
        z
    }
}

fn cumulative_fraction(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut acc = 0.0;
    let cum: Vec<f64> = values
        .map(|v| {
            acc += v;
            acc
        })
        .collect();
    let total = acc.max(f64::MIN_POSITIVE);
    cum.into_iter().map(|c| c / total).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use skeg_lab_core::linalg::relative_error;

    fn test_matrix() -> Mat {
        Mat::from_fn(8, 5, |i, j| {
            ((i * 7 + j * 3) % 11) as f64 + 0.1 * (i as f64)
        })
    }

    #[test]
    fn full_reconstruction_is_exact() {
        let x = test_matrix();
        let svd = Svd::new(x.as_ref()).unwrap();
        assert_eq!(svd.len(), 5);
        assert!(relative_error(x.as_ref(), svd.reconstruct(5).as_ref()) < 1e-12);
    }

    #[test]
    fn singular_values_descending_and_energy_ends_at_one() {
        let svd = Svd::new(test_matrix().as_ref()).unwrap();
        assert!(svd.s.windows(2).all(|w| w[0] >= w[1]));
        assert_relative_eq!(
            *svd.cumulative_energy().last().unwrap(),
            1.0,
            epsilon = 1e-12
        );
    }

    #[test]
    fn eckart_young_error_equals_tail() {
        // ||X - X_r||_F^2 = sum_{k>r} sigma_k^2
        let x = test_matrix();
        let svd = Svd::new(x.as_ref()).unwrap();
        let r = 2;
        let err = (x.as_ref() - svd.reconstruct(r).as_ref()).norm_l2();
        let tail: f64 = svd.s[r..].iter().map(|s| s * s).sum::<f64>().sqrt();
        assert_relative_eq!(err, tail, epsilon = 1e-10);
    }

    /// Graded singular values down to `1e-13 σ₁` in a matrix with a long dimension of
    /// 20 000: the QR path recovers them all to a small multiple of `ε σ₁` (faer's own
    /// SVD of the HAVOK matrix was off by 4e-8 at σ = 1.2e-8).
    #[test]
    fn qr_path_keeps_tiny_singular_values() {
        let (m, n) = (20_000, 10);
        let raw = Mat::from_fn(m, n, |i, j| {
            ((i * 31 + j * 17) as f64 * 0.37).sin() + 0.01 * ((i + j) % 7) as f64
        });
        // Orthonormal factors from the sequential Householder QR, so the test does not
        // depend on how faer splits work across threads.
        let q = HouseholderQr::new(raw.as_ref()).apply_q(Mat::identity(n, n).as_ref());
        let vraw = Mat::from_fn(n, n, |i, j| ((i * n + j) as f64 * 1.3).cos());
        let v = HouseholderQr::new(vraw.as_ref()).apply_q(Mat::identity(n, n).as_ref());
        let sigma: Vec<f64> = (0..n).map(|k| 10f64.powf(-13.0 * k as f64 / 9.0)).collect();
        let qs = Mat::from_fn(m, n, |i, j| q[(i, j)] * sigma[j]);
        let a = qs * v.transpose();
        for x in [a.as_ref(), a.transpose()] {
            let svd = Svd::new_via_qr(x).unwrap();
            for (got, want) in svd.s.iter().zip(&sigma) {
                assert!((got - want).abs() < 3e-14, "{got:e} vs {want:e}");
            }
            assert!(relative_error(x, svd.reconstruct(n).as_ref()) < 1e-13);
            let vtv = svd.v.transpose() * &svd.v;
            assert!((&vtv - Mat::identity(n, n)).norm_l2() < 1e-12);
        }
    }
}
