//! Randomized SVD (Section 1.8): sketch the range of `X` with a random
//! projection, then take an exact SVD of the small projected matrix.

use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use skeg_lab_core::{Mat, MatRef, Result};

use crate::Svd;

/// Tuning parameters for [`randomized_svd`].
#[derive(Clone, Copy, Debug)]
pub struct RsvdOptions {
    /// Extra random samples beyond the target rank (`p` in the book). 5–10 is typical.
    pub oversampling: usize,
    /// Power iterations (`q`): each one sharpens the spectral decay. 1–2 is typical.
    pub power_iters: usize,
    /// RNG seed, for reproducible results.
    pub seed: u64,
}

impl Default for RsvdOptions {
    fn default() -> Self {
        Self {
            oversampling: 10,
            power_iters: 1,
            seed: 0,
        }
    }
}

/// Approximate the leading `r` singular triplets of `x`.
pub fn randomized_svd(x: MatRef<'_>, r: usize, opts: RsvdOptions) -> Result<Svd> {
    let k = (r + opts.oversampling).min(x.ncols()).min(x.nrows());
    let mut rng = StdRng::seed_from_u64(opts.seed);
    let p = Mat::from_fn(x.ncols(), k, |_, _| rng.sample::<f64, _>(StandardNormal));

    // Sample the column space, Z = (X Xᵀ)^q X P, re-orthonormalizing each step for stability.
    let mut q = orthonormalize((x * &p).as_ref());
    for _ in 0..opts.power_iters {
        let w = orthonormalize((x.transpose() * &q).as_ref());
        q = orthonormalize((x * &w).as_ref());
    }

    // Project into the subspace, decompose the small matrix, lift back.
    let y = q.transpose() * x;
    let small = Svd::new(y.as_ref())?;
    Ok(Svd {
        u: &q * &small.u,
        s: small.s,
        v: small.v,
    }
    .truncate(r))
}

fn orthonormalize(a: MatRef<'_>) -> Mat {
    a.qr().compute_thin_Q()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn recovers_low_rank_matrix() {
        // Exact rank-3 matrix: rSVD should match the true singular values.
        let a = Mat::from_fn(60, 3, |i, j| ((i + 1) as f64 * (j as f64 + 0.5)).sin());
        let b = Mat::from_fn(3, 40, |i, j| ((j + 2) as f64 * (i as f64 + 1.3)).cos());
        let x = &a * &b;
        let exact = Svd::new(x.as_ref()).unwrap();
        let approx = randomized_svd(x.as_ref(), 3, RsvdOptions::default()).unwrap();
        for i in 0..3 {
            assert_relative_eq!(approx.s[i], exact.s[i], max_relative = 1e-10);
        }
    }
}
