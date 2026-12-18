//! Small linear-algebra helpers that faer does not provide directly.

use crate::{Mat, MatRef, Result};

/// Frobenius norm `||A||_F`.
pub fn frobenius_norm(a: MatRef<'_>) -> f64 {
    a.norm_l2()
}

/// Relative Frobenius error `||A - B||_F / ||A||_F`.
pub fn relative_error(a: MatRef<'_>, b: MatRef<'_>) -> f64 {
    (a - b).norm_l2() / a.norm_l2()
}

/// Numerical rank: number of singular values above `tol`
/// (default: `max(m, n) * eps * sigma_max`, as in MATLAB's `rank`).
pub fn rank(a: MatRef<'_>, tol: Option<f64>) -> Result<usize> {
    let s = a.singular_values()?;
    let smax = s.iter().copied().fold(0.0, f64::max);
    let tol = tol.unwrap_or(a.nrows().max(a.ncols()) as f64 * f64::EPSILON * smax);
    Ok(s.iter().filter(|&&x| x > tol).count())
}

/// Horizontally concatenate matrices with equal row counts: `[A B C ...]`.
pub fn hstack(blocks: &[MatRef<'_>]) -> Mat {
    let m = blocks.first().map_or(0, |b| b.nrows());
    assert!(
        blocks.iter().all(|b| b.nrows() == m),
        "hstack: row counts differ"
    );
    let n: usize = blocks.iter().map(|b| b.ncols()).sum();
    let mut out = Mat::zeros(m, n);
    let mut j0 = 0;
    for b in blocks {
        out.as_mut()
            .submatrix_mut(0, j0, m, b.ncols())
            .copy_from(*b);
        j0 += b.ncols();
    }
    out
}

/// Vertically concatenate matrices with equal column counts: `[A; B; C; ...]`.
pub fn vstack(blocks: &[MatRef<'_>]) -> Mat {
    let n = blocks.first().map_or(0, |b| b.ncols());
    assert!(
        blocks.iter().all(|b| b.ncols() == n),
        "vstack: column counts differ"
    );
    let m: usize = blocks.iter().map(|b| b.nrows()).sum();
    let mut out = Mat::zeros(m, n);
    let mut i0 = 0;
    for b in blocks {
        out.as_mut()
            .submatrix_mut(i0, 0, b.nrows(), n)
            .copy_from(*b);
        i0 += b.nrows();
    }
    out
}

/// Mean of each row (returns a column of length `nrows`).
pub fn row_means(a: MatRef<'_>) -> Vec<f64> {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)]).sum::<f64>() / a.ncols() as f64)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_of_outer_product_is_one() {
        let a = Mat::from_fn(5, 4, |i, j| (i + 1) as f64 * (j + 2) as f64);
        assert_eq!(rank(a.as_ref(), None).unwrap(), 1);
    }

    #[test]
    fn stacking() {
        let a = Mat::from_fn(2, 2, |i, j| (i + j) as f64);
        let b = Mat::identity(2, 2);
        let h = hstack(&[a.as_ref(), b.as_ref()]);
        let v = vstack(&[a.as_ref(), b.as_ref()]);
        assert_eq!((h.nrows(), h.ncols()), (2, 4));
        assert_eq!((v.nrows(), v.ncols()), (4, 2));
        assert_eq!(h[(1, 3)], 1.0);
        assert_eq!(v[(3, 1)], 1.0);
    }
}
