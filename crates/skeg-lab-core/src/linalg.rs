//! Small linear-algebra helpers that faer does not provide directly.

use faer::Scale;
use faer::linalg::solvers::{DenseSolveCore, Solve, SolveLstsq};

use crate::{C64, Mat, MatRef, Result};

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
    let tol = tol.unwrap_or_else(|| a.nrows().max(a.ncols()) as f64 * f64::EPSILON * smax);
    Ok(s.iter().filter(|&&x| x > tol).count())
}

/// 2-norm condition number `κ(A) = σ_max / σ_min` from the singular values
/// (`np.linalg.cond(A)` and MATLAB's `cond(A)`). For a rectangular `A` it uses the
/// `min(m, n)` singular values; an exactly singular `A` gives `+∞`.
pub fn cond(a: MatRef<'_>) -> Result<f64> {
    let s = a.singular_values()?;
    let smax = s.iter().copied().fold(0.0, f64::max);
    let smin = s.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(if smin > 0.0 {
        smax / smin
    } else {
        f64::INFINITY
    })
}

/// Horizontally concatenate matrices with equal row counts: `[A B C ...]`.
///
/// # Panics
///
/// If the blocks do not all have the same number of rows.
pub fn hstack(blocks: &[MatRef<'_>]) -> Mat {
    let m = blocks.first().map_or(0, MatRef::nrows);
    assert!(
        blocks.iter().all(|b| b.nrows() == m),
        "hstack: row counts differ"
    );
    let n = blocks.iter().map(MatRef::ncols).sum();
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
///
/// # Panics
///
/// If the blocks do not all have the same number of columns.
pub fn vstack(blocks: &[MatRef<'_>]) -> Mat {
    let n = blocks.first().map_or(0, MatRef::ncols);
    assert!(
        blocks.iter().all(|b| b.ncols() == n),
        "vstack: column counts differ"
    );
    let m = blocks.iter().map(MatRef::nrows).sum();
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

/// Every entry, column by column (faer's storage order).
pub fn entries(a: MatRef<'_>) -> impl Iterator<Item = f64> + '_ {
    a.col_iter().flat_map(|col| col.iter().copied())
}

/// Largest absolute entry, `max |a_ij|` (0 for an empty matrix).
pub fn max_abs(a: MatRef<'_>) -> f64 {
    entries(a).fold(0.0, |m, v| m.max(v.abs()))
}

/// Smallest and largest finite entries, or `None` if there are none.
pub fn min_max(a: MatRef<'_>) -> Option<(f64, f64)> {
    entries(a)
        .filter(|v| v.is_finite())
        .fold(None, |acc, v| match acc {
            None => Some((v, v)),
            Some((lo, hi)) => Some((lo.min(v), hi.max(v))),
        })
}

/// Mean of each row (returns a column of length `nrows`).
pub fn row_means(a: MatRef<'_>) -> Vec<f64> {
    a.row_iter()
        .map(|row| row.iter().sum::<f64>() / a.ncols() as f64)
        .collect()
}

/// Diagonal matrix from its diagonal entries (a `1 × 1` matrix for a scalar weight).
pub fn diag(d: &[f64]) -> Mat {
    Mat::from_fn(d.len(), d.len(), |i, j| if i == j { d[i] } else { 0.0 })
}

/// Eigenvalues of a square matrix, sorted by real part then imaginary part.
pub fn eigenvalues(a: MatRef<'_>) -> Result<Vec<C64>> {
    let mut ev = a.eigenvalues()?;
    ev.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
    Ok(ev)
}

/// Inverse of a square matrix via LU with partial pivoting.
///
/// A singular `A` gives non-finite entries rather than an error.
///
/// # Panics
///
/// If `A` is not square.
pub fn inv(a: MatRef<'_>) -> Mat {
    assert_eq!(a.nrows(), a.ncols(), "inv: matrix must be square");
    a.partial_piv_lu().inverse()
}

/// Solve `A X = B` for square `A` (LU with partial pivoting).
///
/// # Panics
///
/// If `A` is not square.
pub fn solve(a: MatRef<'_>, b: MatRef<'_>) -> Mat {
    assert_eq!(a.nrows(), a.ncols(), "solve: A must be square");
    let mut x = b.to_owned();
    a.partial_piv_lu().solve_in_place(&mut x);
    x
}

/// Moore–Penrose pseudoinverse `A⁺` via the thin SVD, dropping singular values below
/// `max(m, n) · ε · σ_max` (MATLAB's `pinv` default). `A⁺ b` is the least-squares
/// solution for tall `A` and the minimum-norm solution for wide `A`.
pub fn pinv(a: MatRef<'_>) -> Result<Mat> {
    let svd = a.thin_svd()?;
    let s = svd.S().column_vector();
    let smax = s.iter().copied().fold(0.0, f64::max);
    let tol = a.nrows().max(a.ncols()) as f64 * f64::EPSILON * smax;
    // A⁺ = (V Σ⁺) Uᵀ: scale V's columns by 1/σ_k (0 below the cutoff), one product.
    let mut vs = svd.V().to_owned();
    for (k, &sk) in s.iter().enumerate() {
        let w = if sk > tol { 1.0 / sk } else { 0.0 };
        vs.col_mut(k).iter_mut().for_each(|x| *x *= w);
    }
    Ok(vs * svd.U().transpose())
}

/// Least-squares solution of `A X = B` for tall `A` (Householder QR).
pub fn solve_lstsq(a: MatRef<'_>, b: MatRef<'_>) -> Mat {
    a.qr().solve_lstsq(b)
}

/// MATLAB's `A \ B` for a rectangular or rank-deficient `A`: the *basic* least-squares
/// solution from QR with column pivoting.
///
/// The numerical rank `r` is the number of diagonal entries of `R` above
/// `max(m, n) · ε · |R₁₁|`; the solution has at most `r` nonzero rows (the pivot
/// columns) and zeros elsewhere. It minimizes `‖A X − B‖` like [`pinv`], but where
/// `pinv` returns the minimum-norm solution spread over every column, this one uses
/// as few columns as the rank allows, which is why the book's backslash fits look
/// sparse next to `pinv` (Sections 4.4 and 4.6). For a full-rank tall `A` it agrees
/// with [`solve_lstsq`].
///
/// # Panics
///
/// If `A` and `B` have different numbers of rows.
pub fn backslash(a: MatRef<'_>, b: MatRef<'_>) -> Mat {
    assert_eq!(a.nrows(), b.nrows(), "A and B need the same number of rows");
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let qr = a.col_piv_qr();
    let r = qr.thin_R();
    let q = qr.compute_thin_Q();
    let r00 = if k > 0 { r[(0, 0)].abs() } else { 0.0 };
    let tol = m.max(n) as f64 * f64::EPSILON * r00;
    let rank = (0..k).take_while(|&i| r[(i, i)].abs() > tol).count();
    // A P = Q R, so column i of R belongs to column perm[i] of A.
    let (perm, _) = qr.P().arrays();
    let c = q.transpose() * b;
    let mut x = Mat::zeros(n, b.ncols());
    for col in 0..b.ncols() {
        // Back substitution on the leading rank × rank block of R.
        let mut z = vec![0.0; rank];
        for i in (0..rank).rev() {
            let s: f64 = (i + 1..rank).map(|j| r[(i, j)] * z[j]).sum();
            z[i] = (c[(i, col)] - s) / r[(i, i)];
        }
        for (i, zi) in z.into_iter().enumerate() {
            x[(perm[i], col)] = zi;
        }
    }
    x
}

/// `log |det A|`, computed from the LU factors so it cannot overflow.
pub fn log_abs_det(a: MatRef<'_>) -> f64 {
    let lu = a.partial_piv_lu();
    lu.U()
        .diagonal()
        .column_vector()
        .iter()
        .map(|u| u.abs().ln())
        .sum()
}

/// Matrix exponential `e^A` by scaling and squaring with a degree-13 Padé
/// approximant (Higham, 2005), the algorithm behind MATLAB's and SciPy's `expm`.
///
/// # Panics
///
/// If `A` is not square.
pub fn expm(a: MatRef<'_>) -> Mat {
    const B: [f64; 14] = [
        64_764_752_532_480_000.0,
        32_382_376_266_240_000.0,
        7_771_770_303_897_600.0,
        1_187_353_796_428_800.0,
        129_060_195_264_000.0,
        10_559_470_521_600.0,
        670_442_572_800.0,
        33_522_128_640.0,
        1_323_241_920.0,
        40_840_800.0,
        960_960.0,
        16_380.0,
        182.0,
        1.0,
    ];
    const THETA_13: f64 = 5.371_920_351_148_152;
    let n = a.nrows();
    assert_eq!(n, a.ncols(), "expm: matrix must be square");

    let norm1 = a
        .col_iter()
        .map(|col| col.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let s = if norm1 > THETA_13 {
        (norm1 / THETA_13).log2().ceil() as i32
    } else {
        0
    };
    let a = a * Scale(0.5f64.powi(s));

    let id = Mat::identity(n, n);
    let a2 = &a * &a;
    let a4 = &a2 * &a2;
    let a6 = &a4 * &a2;
    let lin = |c6: f64, c4: f64, c2: f64, c0: f64| -> Mat {
        &a6 * Scale(c6) + &a4 * Scale(c4) + &a2 * Scale(c2) + &id * Scale(c0)
    };
    let u_inner = &a6 * lin(B[13], B[11], B[9], 0.0) + lin(B[7], B[5], B[3], B[1]);
    let u = &a * u_inner;
    let v = &a6 * lin(B[12], B[10], B[8], 0.0) + lin(B[6], B[4], B[2], B[0]);

    let mut r = solve((&v - &u).as_ref(), (&v + &u).as_ref());
    for _ in 0..s {
        r = &r * &r;
    }
    r
}

#[cfg(test)]
mod tests {
    #[test]
    fn backslash_full_rank_matches_lstsq() {
        let a = Mat::from_fn(8, 3, |i, j| {
            ((i * 3 + j * 5) % 7) as f64 + 0.1 * (i * j) as f64
        });
        let b = Mat::from_fn(8, 2, |i, j| (i as f64 - 3.0) * (j as f64 + 1.0));
        let x = backslash(a.as_ref(), b.as_ref());
        let y = solve_lstsq(a.as_ref(), b.as_ref());
        assert!(relative_error(y.as_ref(), x.as_ref()) < 1e-12);
    }

    #[test]
    fn backslash_rank_deficient_gives_basic_solution() {
        // Column 2 = column 0 + column 1: rank 2, so one coefficient is exactly zero,
        // and the residual is as small as the minimum-norm solution's.
        let a = Mat::from_fn(6, 3, |i, j| {
            let c0 = i as f64;
            let c1 = ((i * i) % 5) as f64;
            [c0, c1, c0 + c1][j]
        });
        let b = Mat::from_fn(6, 1, |i, _| (i as f64 * 0.7).sin());
        let x = backslash(a.as_ref(), b.as_ref());
        assert_eq!(x.col(0).iter().filter(|v| **v == 0.0).count(), 1);
        let xp = pinv(a.as_ref()).unwrap() * &b;
        let res = |x: &Mat| frobenius_norm((&a * x - &b).as_ref());
        assert!((res(&x) - res(&xp)).abs() < 1e-12);
    }

    #[test]
    fn pinv_wide_gives_minimum_norm_solution() {
        let a = Mat::from_fn(3, 5, |i, j| {
            ((i * 7 + j * 3) % 5) as f64 - 1.5 + 0.1 * j as f64
        });
        let ap = pinv(a.as_ref()).unwrap();
        assert_eq!((ap.nrows(), ap.ncols()), (5, 3));
        // Penrose conditions: A A⁺ A = A and A⁺ A A⁺ = A⁺.
        assert!(relative_error(a.as_ref(), (&a * &ap * &a).as_ref()) < 1e-12);
        assert!(relative_error(ap.as_ref(), (&ap * &a * &ap).as_ref()) < 1e-12);
        // A⁺ b solves A x = b and lies in the row space (orthogonal to the null space).
        let b = Mat::from_fn(3, 1, |i, _| [1.0, -2.0, 0.5][i]);
        let x = &ap * &b;
        assert!(relative_error(b.as_ref(), (&a * &x).as_ref()) < 1e-12);
    }

    #[test]
    fn entry_helpers() {
        let a = Mat::from_fn(2, 3, |i, j| {
            if (i, j) == (1, 2) {
                f64::NAN
            } else {
                i as f64 - 2.0 * j as f64
            }
        });
        assert_eq!(entries(a.as_ref()).count(), 6);
        assert_eq!(min_max(a.as_ref()), Some((-4.0, 1.0)));
        assert!((max_abs(Mat::from_fn(1, 2, |_, j| [0.5, -2.0][j]).as_ref()) - 2.0).abs() < 1e-15);
        assert_eq!(min_max(Mat::zeros(0, 0).as_ref()), None);
    }

    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn cond_of_diagonal_and_singular() {
        let d = diag(&[4.0, -0.5, 2.0]);
        assert_relative_eq!(cond(d.as_ref()).unwrap(), 8.0, epsilon = 1e-12);
        assert!(cond(Mat::zeros(2, 2).as_ref()).unwrap().is_infinite());
    }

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
        assert_relative_eq!(h[(1, 3)], 1.0);
        assert_relative_eq!(v[(3, 1)], 1.0);
    }

    #[test]
    fn row_means_of_ramp() {
        let a = Mat::from_fn(2, 3, |i, j| (10 * i + j) as f64);
        assert_eq!(row_means(a.as_ref()), vec![1.0, 11.0]);
    }

    #[test]
    fn expm_rotation() {
        // exp([[0, t], [-t, 0]]) = [[cos t, sin t], [-sin t, cos t]], with t large enough to force scaling.
        let t = 7.3;
        let a = Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 1) => t,
            (1, 0) => -t,
            _ => 0.0,
        });
        let e = expm(a.as_ref());
        assert!((e[(0, 0)] - t.cos()).abs() < 1e-12);
        assert!((e[(0, 1)] - t.sin()).abs() < 1e-12);
        assert!((e[(1, 0)] + t.sin()).abs() < 1e-12);
    }

    #[test]
    fn expm_nilpotent() {
        // exp([[0, 1], [0, 0]]) = [[1, 1], [0, 1]]
        let a = Mat::from_fn(2, 2, |i, j| if i == 0 && j == 1 { 1.0 } else { 0.0 });
        let e = expm(a.as_ref());
        assert!((e[(0, 1)] - 1.0).abs() < 1e-14 && (e[(0, 0)] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn inverse_and_solve() {
        let a = Mat::from_fn(3, 3, |i, j| {
            if i == j {
                4.0
            } else {
                1.0 / (1 + i + j) as f64
            }
        });
        let b = Mat::from_fn(3, 2, |i, j| (i + 2 * j) as f64);
        let x = solve(a.as_ref(), b.as_ref());
        assert!(relative_error(b.as_ref(), (&a * &x).as_ref()) < 1e-14);
        let ai = inv(a.as_ref());
        assert!(relative_error(Mat::identity(3, 3).as_ref(), (&a * &ai).as_ref()) < 1e-14);
        let two_i = Mat::identity(3, 3) * Scale(2.0);
        let d = log_abs_det(two_i.as_ref()).exp();
        assert!((d - 8.0).abs() < 1e-12);
    }
}
