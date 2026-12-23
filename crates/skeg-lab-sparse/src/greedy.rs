//! Greedy sparse recovery (Section 3.3): orthogonal matching pursuit and `CoSaMP`.
//!
//! Both find a `K`-sparse `s` with `Θ s ≈ y` by repeatedly correlating the residual
//! with the columns of `Θ` and refitting by least squares on the selected columns.
//! Ties in `|correlation|` go to the lower index.

use skeg_lab_core::linalg::solve_lstsq;
use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::l1::{mul, mul_t, norm};

/// Result of a greedy recovery.
#[derive(Clone, Debug, PartialEq)]
pub struct GreedySolution {
    /// The recovered sparse vector.
    pub x: Vec<f64>,
    /// Iterations performed.
    pub iterations: usize,
    /// Final relative residual `‖y − Θ x‖ / ‖y‖`.
    pub residual: f64,
}

/// `CoSaMP` (Needell & Tropp 2009): each iteration merges the `2K` columns most
/// correlated with the residual into the current support, solves least squares on
/// the union, and prunes back to the `K` largest entries. Stops when the relative
/// residual falls below `tol` or after `max_iter` iterations.
///
/// # Errors
///
/// [`Error::Dimension`] if `y.len()` differs from the rows of `Θ`;
/// [`Error::InvalidArgument`] if `sparsity` is 0 or `3·sparsity` exceeds the rows.
pub fn cosamp(
    theta: MatRef<'_>,
    y: &[f64],
    sparsity: usize,
    tol: f64,
    max_iter: usize,
) -> Result<GreedySolution> {
    let (p, n) = (theta.nrows(), theta.ncols());
    check(p, y, sparsity, 3 * sparsity)?;
    let ynorm = norm(y);
    let mut x = vec![0.0; n];
    let mut v = y.to_vec();
    let mut iterations = 0;
    let mut residual = 1.0;
    for it in 1..=max_iter {
        iterations = it;
        let proxy = mul_t(theta, &v);
        let mut support = largest(&proxy, 2 * sparsity);
        support.extend((0..n).filter(|&j| x[j] != 0.0));
        support.sort_unstable();
        support.dedup();
        let b = least_squares_on(theta, y, &support);
        // Prune to the K largest of the least-squares solution.
        let mut full = vec![0.0; n];
        for (&j, &bj) in support.iter().zip(&b) {
            full[j] = bj;
        }
        x = vec![0.0; n];
        for j in largest(&full, sparsity) {
            x[j] = full[j];
        }
        v = sub(y, &mul(theta, &x));
        residual = norm(&v) / ynorm;
        if residual < tol {
            break;
        }
    }
    Ok(GreedySolution {
        x,
        iterations,
        residual,
    })
}

/// Orthogonal matching pursuit: add the column most correlated with the residual,
/// refit by least squares on all selected columns, repeat until `sparsity` columns
/// are chosen or the relative residual falls below `tol`.
///
/// # Errors
///
/// As [`cosamp`], requiring only `sparsity ≤` rows.
pub fn omp(theta: MatRef<'_>, y: &[f64], sparsity: usize, tol: f64) -> Result<GreedySolution> {
    let (p, n) = (theta.nrows(), theta.ncols());
    check(p, y, sparsity, sparsity)?;
    let ynorm = norm(y);
    let mut support: Vec<usize> = Vec::with_capacity(sparsity);
    let mut x = vec![0.0; n];
    let mut v = y.to_vec();
    let mut residual = 1.0;
    while support.len() < sparsity && residual >= tol {
        let proxy = mul_t(theta, &v);
        let Some(j) = largest(&proxy, n)
            .into_iter()
            .find(|j| !support.contains(j))
        else {
            break;
        };
        support.push(j);
        let b = least_squares_on(theta, y, &support);
        x = vec![0.0; n];
        for (&k, &bk) in support.iter().zip(&b) {
            x[k] = bk;
        }
        v = sub(y, &mul(theta, &x));
        residual = norm(&v) / ynorm;
    }
    Ok(GreedySolution {
        x,
        iterations: support.len(),
        residual,
    })
}

fn check(p: usize, y: &[f64], sparsity: usize, needed: usize) -> Result<()> {
    if y.len() != p {
        return Err(Error::Dimension(format!(
            "Θ has {p} rows, y has {}",
            y.len()
        )));
    }
    if sparsity == 0 || needed > p {
        return Err(Error::InvalidArgument(format!(
            "sparsity {sparsity} needs at least {needed} measurements, have {p}"
        )));
    }
    Ok(())
}

/// Indices of the `k` largest `|v|`, ties to the lower index, in that order.
fn largest(v: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

fn least_squares_on(theta: MatRef<'_>, y: &[f64], support: &[usize]) -> Vec<f64> {
    let ts = Mat::from_fn(theta.nrows(), support.len(), |i, k| theta[(i, support[k])]);
    let yc = Mat::from_fn(y.len(), 1, |i, _| y[i]);
    let sol = solve_lstsq(ts.as_ref(), yc.as_ref());
    (0..support.len()).map(|k| sol[(k, 0)]).collect()
}

fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use rand_distr::StandardNormal;

    fn problem() -> (Mat, Vec<f64>, Vec<f64>) {
        let mut rng = StdRng::seed_from_u64(11);
        let (p, n) = (60, 200);
        let theta = Mat::from_fn(p, n, |_, _| rng.sample::<f64, _>(StandardNormal));
        let mut s = vec![0.0; n];
        for (j, v) in [(3, 2.0), (50, -1.0), (120, 1.5), (199, -0.8), (77, 1.2)] {
            s[j] = v;
        }
        let y = mul(theta.as_ref(), &s);
        (theta, s, y)
    }

    #[test]
    fn cosamp_recovers_exactly_sparse_signal() {
        let (theta, s, y) = problem();
        let sol = cosamp(theta.as_ref(), &y, 5, 1e-12, 50).unwrap();
        assert!(sol.residual < 1e-12);
        for (a, b) in sol.x.iter().zip(&s) {
            assert_relative_eq!(a, b, epsilon = 1e-10);
        }
    }

    #[test]
    fn omp_recovers_exactly_sparse_signal() {
        let (theta, s, y) = problem();
        let sol = omp(theta.as_ref(), &y, 5, 1e-12).unwrap();
        assert_eq!(sol.iterations, 5);
        for (a, b) in sol.x.iter().zip(&s) {
            assert_relative_eq!(a, b, epsilon = 1e-10);
        }
    }

    #[test]
    fn largest_breaks_ties_by_index() {
        assert_eq!(largest(&[1.0, -3.0, 3.0, 0.5], 2), vec![1, 2]);
    }
}
