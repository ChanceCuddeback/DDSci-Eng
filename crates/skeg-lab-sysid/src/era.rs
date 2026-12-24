//! Eigensystem realization algorithm and observer/Kalman filter identification
//! (Brunton & Kutz, Sec. 9.3).
//!
//! * [`era`] builds a balanced discrete-time model from impulse-response
//!   samples (Markov parameters), with no access to `A, B, C` or an adjoint.
//! * [`okid`] recovers those Markov parameters from the response to an
//!   arbitrary input, such as random forcing, so ERA can run on experiments
//!   where a clean impulse is impractical.

use skeg_lab_control::Discrete;
use skeg_lab_core::{Error, Mat, MatRef, Result};

/// A model identified by [`era`].
#[derive(Clone, Debug)]
pub struct Era {
    /// Reduced balanced model `x̃ₖ₊₁ = Ãx̃ₖ + B̃uₖ`, `yₖ = C̃x̃ₖ + Duₖ` (Eq. 9.44).
    pub model: Discrete,
    /// All singular values of the Hankel matrix `H`; the first `r` were kept.
    pub hsv: Vec<f64>,
}

/// Eigensystem realization algorithm (Juang & Pappa 1985; Code 9.3).
///
/// `markov[k]` is the `p × q` output at step `k` of a unit-pulse response, one
/// column per input: `markov[0] = D`, `markov[k] = C A^{k−1} B` (what
/// [`Discrete::markov`] returns). From the `mo × mc` block-Hankel matrix
/// `H = [markov[1 + i + j]]` and its shift `H′ = [markov[2 + i + j]]`
/// (Eqs. 9.40, 9.42), with the rank-`r` SVD `H ≈ Ũ Σ̃ Ṽᵀ`:
///
/// ```text
/// Ã = Σ̃^{−1/2} Ũᵀ H′ Ṽ Σ̃^{−1/2}
/// B̃ = first q columns of Σ̃^{1/2} Ṽᵀ      C̃ = first p rows of Ũ Σ̃^{1/2}
/// ```
///
/// The model has sample period `dt`.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if fewer than `mo + mc + 1` Markov parameters are
/// given, they differ in shape, or `r` is zero or above the rank of `H`; SVD
/// errors.
pub fn era(markov: &[Mat], mo: usize, mc: usize, r: usize, dt: f64) -> Result<Era> {
    let Some(first) = markov.first() else {
        return Err(Error::InvalidArgument("era: no Markov parameters".into()));
    };
    let (p, q) = (first.nrows(), first.ncols());
    if markov.len() < mo + mc + 1 {
        return Err(Error::InvalidArgument(format!(
            "era: need at least mo + mc + 1 = {} Markov parameters, got {}",
            mo + mc + 1,
            markov.len()
        )));
    }
    if markov.iter().any(|m| m.nrows() != p || m.ncols() != q) {
        return Err(Error::InvalidArgument(
            "era: Markov parameters differ in shape".into(),
        ));
    }
    let block_hankel = |shift: usize| {
        Mat::from_fn(p * mo, q * mc, |i, j| {
            markov[shift + i / p + j / q][(i % p, j % q)]
        })
    };
    let h = block_hankel(1);
    let h2 = block_hankel(2);
    let svd = h.thin_svd()?;
    let hsv: Vec<f64> = svd.S().column_vector().iter().copied().collect();
    if r == 0 || r > hsv.len() || hsv[r - 1] <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "era: order {r} is not supported by the Hankel matrix"
        )));
    }
    let u = svd.U().subcols(0, r);
    let v = svd.V().subcols(0, r);
    let inv_sqrt = Mat::from_fn(r, r, |i, j| if i == j { 1.0 / hsv[i].sqrt() } else { 0.0 });
    let a = &inv_sqrt * u.transpose() * &h2 * v * &inv_sqrt;
    let b = &inv_sqrt * u.transpose() * h.as_ref().subcols(0, q);
    let c = h.as_ref().subrows(0, p) * v * &inv_sqrt;
    let model = Discrete::new(a, b, c, first.clone(), dt)?;
    Ok(Era { model, hsv })
}

/// Observer/Kalman filter identification (Juang et al. 1993; Code 9.4): the
/// first `l + 1` Markov parameters `[D, CB, CAB, …]` of a linear system, from
/// outputs `y` (`p × m`) driven by inputs `u` (`q × m`) from rest.
///
/// The data are fit by an ARX model, the observer Markov parameters `S̄` of the
/// system augmented with an observer that has `l` steps of memory
/// (Eqs. 9.49–9.52), by `S̄ = y V⁺`; singular values of `V` below
/// `rcond · σ_max` are dropped in the pseudo-inverse (as `numpy.linalg.pinv`).
/// The system Markov parameters then follow from Eq. 9.55:
///
/// ```text
/// Y₀ = D,   Yₖ = S̄ₖ⁽¹⁾ + Σ_{i=1..k} S̄ᵢ⁽²⁾ Y_{k−i}
/// ```
///
/// where `S̄ₖ⁽¹⁾` (`p × q`) multiplies past inputs and `S̄ₖ⁽²⁾` (`p × p`) past
/// outputs. (The Python port of Code 9.4 sums only to `k − 1`, dropping the
/// `S̄ₖ₋₁⁽²⁾ Y₁` term; with exact data that is visibly wrong from `Y₂` on.)
///
/// Choose `l` at least the observability index of the system, so a deadbeat
/// observer exists; the book uses five times the model order.
///
/// # Errors
///
/// [`Error::Dimension`] if `y` and `u` have different lengths, SVD errors.
pub fn okid(y: MatRef<'_>, u: MatRef<'_>, l: usize, rcond: f64) -> Result<Vec<Mat>> {
    let (p, m) = (y.nrows(), y.ncols());
    let q = u.nrows();
    if u.ncols() != m {
        return Err(Error::Dimension(format!(
            "okid: y has {m} samples, u has {}",
            u.ncols()
        )));
    }
    // Regressor V: current input, then [u; y] delayed by 1..l samples.
    let rows = q + (q + p) * l;
    let v = Mat::from_fn(rows, m, |i, j| {
        if i < q {
            return u[(i, j)];
        }
        let (delay, k) = ((i - q) / (q + p) + 1, (i - q) % (q + p));
        match j.checked_sub(delay) {
            Some(t) if k < q => u[(k, t)],
            Some(t) => y[(k - q, t)],
            None => 0.0,
        }
    });
    // Ybar = y V⁺ through the thin SVD V = U S Wᵀ.
    let svd = v.thin_svd()?;
    let s = svd.S().column_vector();
    let s_max = s.iter().copied().fold(0.0, f64::max);
    let keep = s.iter().take_while(|&&x| x > rcond * s_max).count();
    let s_inv = Mat::from_fn(keep, keep, |i, j| if i == j { 1.0 / s[i] } else { 0.0 });
    let ybar = y * svd.V().subcols(0, keep) * &s_inv * svd.U().subcols(0, keep).transpose();

    let d = ybar.as_ref().subcols(0, q).to_owned();
    let block = |k: usize| q + (q + p) * (k - 1);
    let mut markov = Vec::with_capacity(l + 1);
    markov.push(d);
    for k in 1..=l {
        let mut yk = ybar.as_ref().subcols(block(k), q).to_owned();
        for i in 1..=k {
            yk += ybar.as_ref().subcols(block(i) + q, p) * &markov[k - i];
        }
        markov.push(yk);
    }
    Ok(markov)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, StandardNormal};

    /// A 4-state, 2-input, 1-output stable system with a feedthrough term.
    fn test_system() -> Discrete {
        let a = Mat::from_fn(4, 4, |i, j| {
            [
                [0.8, 0.2, 0.0, 0.0],
                [-0.2, 0.8, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.1],
                [0.0, 0.0, 0.0, -0.6],
            ][i][j]
        });
        let b = Mat::from_fn(4, 2, |i, j| {
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, -1.0]][i][j]
        });
        let c = Mat::from_fn(1, 4, |_, j| [1.0, 0.5, -1.0, 2.0][j]);
        let d = Mat::from_fn(1, 2, |_, j| [0.3, -0.1][j]);
        Discrete::new(a, b, c, d, 1.0).unwrap()
    }

    fn max_markov_error(a: &[Mat], b: &[Mat]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).norm_l2())
            .fold(0.0, f64::max)
    }

    #[test]
    fn era_recovers_a_minimal_realization() {
        let sys = test_system();
        let h = sys.markov(41);
        let id = era(&h, 20, 20, 4, 1.0).unwrap();
        assert!(
            id.hsv[4] < 1e-10 * id.hsv[0],
            "true order is 4: {:?}",
            &id.hsv[..6]
        );
        let err = max_markov_error(&h, &id.model.markov(41));
        assert!(err < 1e-10, "Markov parameters differ by {err:e}");
        assert!(era(&h, 30, 20, 4, 1.0).is_err());
    }

    #[test]
    fn okid_recovers_markov_parameters_from_random_input() {
        let sys = test_system();
        let mut rng = StdRng::seed_from_u64(1);
        let m = 400;
        let u = Mat::from_fn(2, m, |_, _| StandardNormal.sample(&mut rng));
        let y = sys.simulate(u.as_ref(), &[0.0; 4]).unwrap().y;
        let l = 10;
        let h = okid(y.as_ref(), u.as_ref(), l, 1e-10).unwrap();
        let err = max_markov_error(&h, &sys.markov(l + 1));
        assert!(err < 1e-9, "OKID Markov parameters differ by {err:e}");
    }
}
