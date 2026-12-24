//! Pole placement.

use skeg_lab_core::linalg::{inv, rank};
use skeg_lab_core::{C64, Error, Mat, MatRef, Result};

use crate::ctrb;

/// Gain `K` such that `eig(A − BK)` equals `poles`, for a **single-input** system,
/// via Ackermann's formula `K = [0 … 0 1] 𝒞⁻¹ φ(A)`.
///
/// Complex poles must come in conjugate pairs. Ackermann's formula is numerically
/// poor for large `n` (it inverts the controllability matrix); it is fine for the
/// small systems in the book. Multi-input placement is not implemented.
pub fn place(a: MatRef<'_>, b: MatRef<'_>, poles: &[C64]) -> Result<Mat> {
    let n = a.nrows();
    if b.ncols() != 1 {
        return Err(Error::InvalidArgument(
            "place: only single-input systems are supported".into(),
        ));
    }
    if poles.len() != n {
        return Err(Error::Dimension(format!(
            "place: need {n} poles, got {}",
            poles.len()
        )));
    }
    let c = ctrb(a, b);
    if rank(c.as_ref(), None)? < n {
        return Err(Error::InvalidArgument(
            "place: (A, B) is not controllable".into(),
        ));
    }

    // Desired characteristic polynomial, coefficients from highest degree: [1, a_{n-1}, …, a_0].
    let mut coeffs = vec![C64::new(1.0, 0.0)];
    for &p in poles {
        let mut next = vec![C64::new(0.0, 0.0); coeffs.len() + 1];
        for (k, &ck) in coeffs.iter().enumerate() {
            next[k] += ck;
            next[k + 1] -= ck * p;
        }
        coeffs = next;
    }
    if coeffs
        .iter()
        .any(|c| c.im.abs() > 1e-9 * (1.0 + c.re.abs()))
    {
        return Err(Error::InvalidArgument(
            "place: complex poles must come in conjugate pairs".into(),
        ));
    }

    // φ(A) by Horner's rule.
    let mut phi = Mat::identity(n, n);
    for c in &coeffs[1..] {
        phi = &phi * a + Mat::identity(n, n) * faer::Scale(c.re);
    }
    let last_row = inv(c.as_ref()).as_ref().subrows(n - 1, 1).to_owned();
    Ok(last_row * phi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_poles() {
        let a = Mat::from_fn(3, 3, |i, j| match (i, j) {
            (0, 1) | (1, 2) => 1.0,
            (2, 0) => 2.0,
            (2, 2) => -0.5,
            _ => 0.0,
        });
        let b = Mat::from_fn(3, 1, |i, _| if i == 2 { 1.0 } else { 0.0 });
        let want = [
            C64::new(-1.0, 0.0),
            C64::new(-2.0, 1.0),
            C64::new(-2.0, -1.0),
        ];
        let k = place(a.as_ref(), b.as_ref(), &want).unwrap();
        let mut got = (&a - &b * &k).eigenvalues().unwrap();
        got.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
        let mut want = want.to_vec();
        want.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).norm() < 1e-9, "{g} vs {w}");
        }
    }
}
