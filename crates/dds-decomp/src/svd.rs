//! Thin SVD `X = U Σ Vᵀ` with helpers for truncation and low-rank approximation.

use dds_core::{Mat, MatRef, Result};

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
    use dds_core::linalg::relative_error;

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
}
