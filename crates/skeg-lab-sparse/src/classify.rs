//! Sparse representation classification (Section 3.6; Wright et al. 2009).
//!
//! A test sample is written as a sparse combination of all training samples, found by
//! [`basis_pursuit`](crate::basis_pursuit) on a column-normalized library. The class
//! whose training samples alone best reproduce the test sample wins.

use skeg_lab_core::{Error, MatRef, Result};

use crate::l1::{mul, norm};

/// Relative reconstruction error of `x` from each class's coefficients alone:
/// `‖x − A_k c_k‖ / ‖x‖`, for training matrix `A` whose columns come in consecutive
/// blocks of `class_size` per class (the book's `binErr`).
///
/// # Errors
///
/// [`Error::Dimension`] if `coeffs` does not match the columns of `A`, `x` does not
/// match its rows, or the columns do not split evenly into classes.
pub fn class_residuals(
    train: MatRef<'_>,
    coeffs: &[f64],
    class_size: usize,
    x: &[f64],
) -> Result<Vec<f64>> {
    let (m, n) = (train.nrows(), train.ncols());
    if coeffs.len() != n || x.len() != m || class_size == 0 || n % class_size != 0 {
        return Err(Error::Dimension(format!(
            "train {m} × {n}, {} coefficients, sample of {}, classes of {class_size}",
            coeffs.len(),
            x.len()
        )));
    }
    let xn = norm(x);
    Ok((0..n / class_size)
        .map(|k| {
            let mut c = vec![0.0; n];
            let block = k * class_size..(k + 1) * class_size;
            c[block.clone()].copy_from_slice(&coeffs[block]);
            let fit = mul(train, &c);
            x.iter()
                .zip(&fit)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt()
                / xn
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_lab_core::Mat;

    #[test]
    fn residual_is_smallest_for_the_generating_class() {
        let train = Mat::from_fn(4, 4, |i, j| if i == j { 1.0 } else { 0.1 });
        let coeffs = [0.0, 0.0, 1.0, 0.5];
        let x = mul(train.as_ref(), &coeffs);
        let r = class_residuals(train.as_ref(), &coeffs, 2, &x).unwrap();
        assert!(r[1] < 1e-15 && r[0] > 0.9);
    }
}
