//! Hankel alternative view of Koopman, HAVOK (Sec. 7.5, Code 7.3).
//!
//! A scalar time series is stacked into a Hankel matrix `H` (`mo` delays). Its SVD
//! `H = U Σ Vᵀ` gives eigen-time-delay coordinates: the columns of `V`. A linear
//! regression `dv/dt = Ξᵀ v` on the first `r` of them is excellent for the first
//! `r − 1` coordinates but not for the last, so HAVOK keeps
//!
//! ```text
//! d/dt v = A v + B v_r,   v = (v₁, …, v_{r−1}),
//! ```
//!
//! with `v_r` treated as an external forcing. For the Lorenz system, bursts in `v_r`
//! precede the switches between the attractor's lobes.

use skeg_lab_control::{StateSpace, lsim};
use skeg_lab_core::linalg::solve_lstsq;
use skeg_lab_core::{Error, Mat, MatRef, Result};
use skeg_lab_decomp::Svd;

use crate::hankel;

/// Result of [`havok`].
#[derive(Clone, Debug)]
pub struct Havok {
    /// Linear dynamics of the first `r − 1` delay coordinates, `(r−1) × (r−1)`.
    pub a: Mat,
    /// Forcing input matrix, `(r−1) × 1`.
    pub b: Mat,
    /// Full regression coefficients `Ξ` (`r × r`), with `dv/dt ≈ v Ξ` row by row.
    pub xi: Mat,
    /// Eigen-time-delay coordinates used in the fit: rows are samples (the first and
    /// last two of `V` are trimmed, as the derivative needs them), columns `v₁ … v_r`.
    pub v: Mat,
    /// Their time derivatives (fourth-order central differences), same shape as `v`.
    pub dv: Mat,
    /// Singular values of the Hankel matrix.
    pub singular_values: Vec<f64>,
}

impl Havok {
    /// Rank `r` of the model (`r − 1` linear states plus the forcing).
    pub fn rank(&self) -> usize {
        self.xi.nrows()
    }

    /// The forcing `v_r(t)`, one value per row of [`Havok::v`].
    pub fn forcing(&self) -> Vec<f64> {
        self.v.col(self.rank() - 1).iter().copied().collect()
    }

    /// Simulate the forced linear model from the first sample of `v₁ … v_{r−1}`,
    /// driven by the measured forcing (zero-order hold, like MATLAB's `lsim`).
    /// Returns the states as a `samples × (r−1)` matrix aligned with [`Havok::v`].
    ///
    /// # Errors
    ///
    /// Propagates failures from building or simulating the state-space model.
    pub fn simulate(&self, dt: f64) -> Result<Mat> {
        let n = self.rank() - 1;
        let sys = StateSpace::new(
            self.a.clone(),
            self.b.clone(),
            Mat::identity(n, n),
            Mat::zeros(n, 1),
        )?;
        let u = Mat::from_fn(1, self.v.nrows(), |_, k| self.v[(k, n)]);
        let x0: Vec<f64> = (0..n).map(|j| self.v[(0, j)]).collect();
        let out = lsim(&sys, u.as_ref(), dt, &x0)?;
        Ok(out.y.transpose().to_owned())
    }
}

/// Fourth-order central difference of each column of `v` (rows are samples spaced
/// `dt`): `(−v[i+2] + 8 v[i+1] − 8 v[i−1] + v[i−2]) / (12 dt)` for every interior
/// row, so the result has two rows fewer at each end.
///
/// # Panics
///
/// If `v` has fewer than five rows.
pub fn central_difference4(v: MatRef<'_>, dt: f64) -> Mat {
    assert!(v.nrows() >= 5, "need at least five samples");
    Mat::from_fn(v.nrows() - 4, v.ncols(), |i, j| {
        let i = i + 2;
        (-v[(i + 2, j)] + 8.0 * v[(i + 1, j)] - 8.0 * v[(i - 1, j)] + v[(i - 2, j)]) / (12.0 * dt)
    })
}

/// HAVOK model of the series `x` (sampled every `dt`) with `stackmax` delays and rank
/// `r`: Code 7.3. The Hankel matrix has `len − stackmax` columns, as in the book.
///
/// The derivative uses every interior sample (the notebook's choice; the book's MATLAB
/// loop stops one sample short).
///
/// # Errors
///
/// [`Error::Dimension`] if `r < 2`, `r > stackmax`, or the series is too short;
/// propagates SVD failures.
pub fn havok(x: &[f64], stackmax: usize, r: usize, dt: f64) -> Result<Havok> {
    if r < 2 || r > stackmax || x.len() < stackmax + 6 {
        return Err(Error::Dimension(format!(
            "havok: need 2 <= r <= stackmax and len >= stackmax + 6 (r = {r}, stackmax = {stackmax}, len = {})",
            x.len()
        )));
    }
    let h = hankel(&x[..x.len() - 1], stackmax);
    let svd = Svd::new_via_qr(h.as_ref())?;
    let v_full = svd.v.subcols(0, r);
    let dv = central_difference4(v_full, dt);
    let v = v_full.subrows(2, v_full.nrows() - 4).to_owned();
    let xi = solve_lstsq(v.as_ref(), dv.as_ref());
    let a = xi.submatrix(0, 0, r - 1, r - 1).transpose().to_owned();
    let b = Mat::from_fn(r - 1, 1, |i, _| xi[(r - 1, i)]);
    Ok(Havok {
        a,
        b,
        xi,
        v,
        dv,
        singular_values: svd.s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn central_difference_is_exact_for_quartics() {
        let dt = 0.1;
        let v = Mat::from_fn(9, 1, |i, _| (i as f64 * dt).powi(4));
        let d = central_difference4(v.as_ref(), dt);
        for i in 0..d.nrows() {
            let t = (i + 2) as f64 * dt;
            assert!((d[(i, 0)] - 4.0 * t.powi(3)).abs() < 1e-10);
        }
    }

    /// A sum of two sinusoids lies in a 4-dimensional delay subspace: HAVOK at rank 5
    /// fits the first four coordinates with a linear model whose eigenvalues are the
    /// two frequencies, and the forcing coordinate barely matters.
    #[test]
    fn linear_series_gives_its_frequencies() {
        let dt = 0.01;
        let x: Vec<f64> = (0..4000)
            .map(|k| {
                let t = f64::from(k) * dt;
                (1.0 * t).sin() + 0.5 * (3.0 * t).cos()
            })
            .collect();
        let model = havok(&x, 50, 5, dt).unwrap();
        let mut freqs: Vec<f64> = skeg_lab_core::linalg::eigenvalues(model.a.as_ref())
            .unwrap()
            .iter()
            .map(|e| e.im.abs())
            .collect();
        freqs.sort_by(f64::total_cmp);
        assert!(
            (freqs[0] - 1.0).abs() < 1e-3 && (freqs[3] - 3.0).abs() < 1e-3,
            "{freqs:?}"
        );
        let sim = model.simulate(dt).unwrap();
        let err = (0..sim.nrows())
            .map(|k| (sim[(k, 0)] - model.v[(k, 0)]).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-3, "simulation error {err}");
        assert!(havok(&x, 5, 6, dt).is_err());
    }
}
