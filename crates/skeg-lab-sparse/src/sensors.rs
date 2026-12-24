//! Sparse sensor placement (Section 3.8): choose `p` measurement locations that let a
//! signal in a known `r`-dimensional basis be reconstructed from point samples.
//!
//! The greedy QR pivots of `Ψ_rᵀ` (Drmač & Gugercin's Q-DEIM; Manohar et al. 2018)
//! pick the rows of `Ψ_r` that keep `C Ψ_r` well conditioned.

use skeg_lab_core::linalg::pinv;
use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::l1::mul;

/// Sensor locations: the first `p` column pivots of a QR factorization of `Ψ_rᵀ`
/// (`n × r` basis, so `Ψ_rᵀ` is `r × n`), in pivot order.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if `p` is zero or exceeds `min(n, r)`: pivoted QR of
/// `Ψ_rᵀ` yields at most `r` informative pivots.
pub fn qr_sensors(psi: MatRef<'_>, p: usize) -> Result<Vec<usize>> {
    let (n, r) = (psi.nrows(), psi.ncols());
    if p == 0 || p > n.min(r) {
        return Err(Error::InvalidArgument(format!(
            "need 1 ≤ p ≤ min(n, r) = {}, got {p}",
            n.min(r)
        )));
    }
    let qr = psi.transpose().col_piv_qr();
    let (perm, _) = qr.P().arrays();
    Ok(perm[..p].to_vec())
}

/// Least-squares reconstruction `x̂ = Ψ_r (C Ψ_r)⁺ y` from measurements `y` of the
/// rows `sensors` of a signal in the span of `Ψ_r` (Eq. 3.24).
///
/// # Errors
///
/// [`Error::Dimension`] if `y` and `sensors` differ in length; an index out of range;
/// SVD failure.
pub fn reconstruct(psi: MatRef<'_>, sensors: &[usize], y: &[f64]) -> Result<Vec<f64>> {
    if y.len() != sensors.len() {
        return Err(Error::Dimension(format!(
            "{} sensors but {} measurements",
            sensors.len(),
            y.len()
        )));
    }
    if let Some(&bad) = sensors.iter().find(|&&i| i >= psi.nrows()) {
        return Err(Error::Dimension(format!(
            "sensor {bad} out of range for {} rows",
            psi.nrows()
        )));
    }
    let c_psi = Mat::from_fn(sensors.len(), psi.ncols(), |i, j| psi[(sensors[i], j)]);
    let coeffs = mul(pinv(c_psi.as_ref())?.as_ref(), y);
    Ok(mul(psi, &coeffs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn exact_reconstruction_of_a_signal_in_the_basis() {
        // A 3-term cosine basis on 50 points: 3 well-placed samples suffice.
        let n = 50;
        let psi = Mat::from_fn(n, 3, |i, k| {
            (std::f64::consts::PI * (k as f64) * (i as f64 + 0.5) / n as f64).cos()
        });
        let sensors = qr_sensors(psi.as_ref(), 3).unwrap();
        assert_eq!(sensors.len(), 3);
        let x: Vec<f64> = mul(psi.as_ref(), &[0.5, -1.0, 2.0]);
        let y: Vec<f64> = sensors.iter().map(|&i| x[i]).collect();
        let xh = reconstruct(psi.as_ref(), &sensors, &y).unwrap();
        for (a, b) in xh.iter().zip(&x) {
            assert_relative_eq!(a, b, epsilon = 1e-10);
        }
        assert!(qr_sensors(psi.as_ref(), 4).is_err());
    }
}
