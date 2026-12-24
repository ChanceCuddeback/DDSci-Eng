//! Small dense helpers for the `d × d` covariance matrices of GMM and QDA.

use skeg_lab_core::{Error, Mat, MatRef, Result};

/// Lower Cholesky factor `L` with `A = L Lᵀ`.
pub(crate) fn cholesky(a: MatRef<'_>) -> Result<Mat> {
    let n = a.nrows();
    let mut l = Mat::zeros(n, n);
    for j in 0..n {
        let mut d = a[(j, j)];
        for k in 0..j {
            d -= l[(j, k)] * l[(j, k)];
        }
        if d <= 0.0 || !d.is_finite() {
            return Err(Error::InvalidArgument(
                "covariance matrix is not positive definite".into(),
            ));
        }
        let djj = d.sqrt();
        l[(j, j)] = djj;
        for i in j + 1..n {
            let mut s = a[(i, j)];
            for k in 0..j {
                s -= l[(i, k)] * l[(j, k)];
            }
            l[(i, j)] = s / djj;
        }
    }
    Ok(l)
}

/// Solve `L z = b` for lower-triangular `L`.
pub(crate) fn forward_sub(l: MatRef<'_>, b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut z = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[(i, k)] * z[k];
        }
        z[i] = s / l[(i, i)];
    }
    z
}

/// `Σ log L_ii`, i.e. `½ log det A` for `A = L Lᵀ`.
pub(crate) fn half_log_det(l: MatRef<'_>) -> f64 {
    (0..l.nrows()).map(|i| l[(i, i)].ln()).sum()
}

/// `log Σ exp(v)` without overflow.
pub(crate) fn logsumexp(v: &[f64]) -> f64 {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if m.is_infinite() {
        return m;
    }
    m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// Squared Euclidean distance between two rows given as iterators.
pub(crate) fn sq_dist(a: MatRef<'_>, i: usize, b: MatRef<'_>, j: usize) -> f64 {
    (0..a.ncols())
        .map(|k| {
            let d = a[(i, k)] - b[(j, k)];
            d * d
        })
        .sum()
}

/// Mean of the rows of `x` selected by `idx`.
pub(crate) fn mean_rows(x: MatRef<'_>, idx: &[usize]) -> Vec<f64> {
    let d = x.ncols();
    let mut m = vec![0.0; d];
    for &i in idx {
        for (k, mk) in m.iter_mut().enumerate() {
            *mk += x[(i, k)];
        }
    }
    let n = idx.len() as f64;
    for v in &mut m {
        *v /= n;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn cholesky_reconstructs() {
        let a = Mat::from_fn(3, 3, |i, j| {
            [[4.0, 2.0, 0.6], [2.0, 5.0, 1.0], [0.6, 1.0, 3.0]][i][j]
        });
        let l = cholesky(a.as_ref()).unwrap();
        let llt = &l * l.transpose();
        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(llt[(i, j)], a[(i, j)], epsilon = 1e-14);
            }
        }
        let z = forward_sub(l.as_ref(), &[1.0, 2.0, 3.0]);
        let lz = &l * Mat::from_fn(3, 1, |i, _| z[i]);
        assert_relative_eq!(lz[(2, 0)], 3.0, epsilon = 1e-14);
        assert!(
            cholesky(Mat::from_fn(2, 2, |i, j| if i == j { -1.0 } else { 0.0 }).as_ref()).is_err()
        );
    }

    #[expect(clippy::float_cmp, reason = "−∞ is exact")]
    #[test]
    fn logsumexp_is_stable() {
        assert_relative_eq!(logsumexp(&[1000.0, 1000.0]), 1000.0 + 2f64.ln());
        assert_eq!(logsumexp(&[f64::NEG_INFINITY]), f64::NEG_INFINITY);
    }
}
