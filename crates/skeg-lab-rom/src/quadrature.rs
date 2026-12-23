//! Quadrature weights for the time integral of the two-point correlation (Section 11.4).
//!
//! The method of snapshots is the rectangle/trapezoid rule applied to
//! `R = (1/T) ∫ u u* dt` (Eqs. 11.58–11.60); higher-order Newton–Cotes rules
//! (Eq. 11.66) weight the snapshots unevenly. Pass these to
//! [`Pod::weighted`](crate::Pod::weighted).

use skeg_lab_core::{Error, Result};

/// Composite trapezoid weights `Δt/2 · [1, 2, 2, …, 2, 1]` for `m` equally spaced
/// samples (Eq. 11.68). One sample gets weight `Δt`.
pub fn trapezoid_weights(m: usize, dt: f64) -> Vec<f64> {
    match m {
        0 => Vec::new(),
        1 => vec![dt],
        _ => (0..m)
            .map(|j| if j == 0 || j == m - 1 { 0.5 * dt } else { dt })
            .collect(),
    }
}

/// Composite Simpson weights `Δt/3 · [1, 4, 2, 4, …, 2, 4, 1]` for an odd number
/// `m ≥ 3` of equally spaced samples (Eqs. 11.66b and 11.70).
pub fn simpson_weights(m: usize, dt: f64) -> Result<Vec<f64>> {
    if m < 3 || m % 2 == 0 {
        return Err(Error::InvalidArgument(format!(
            "Simpson's rule needs an odd number of samples >= 3, got {m}"
        )));
    }
    Ok((0..m)
        .map(|j| {
            let w = if j == 0 || j == m - 1 {
                1.0
            } else if j % 2 == 1 {
                4.0
            } else {
                2.0
            };
            w * dt / 3.0
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn integrate(w: &[f64], f: impl Fn(f64) -> f64, dt: f64) -> f64 {
        w.iter()
            .enumerate()
            .map(|(j, wj)| wj * f(j as f64 * dt))
            .sum()
    }

    #[test]
    fn rules_integrate_polynomials() {
        let (m, dt) = (11, 0.1);
        // Trapezoid is exact for lines, Simpson for cubics (on [0, 1]).
        let t = trapezoid_weights(m, dt);
        assert_relative_eq!(integrate(&t, |x| 3.0 * x + 1.0, dt), 2.5, epsilon = 1e-12);
        let s = simpson_weights(m, dt).unwrap();
        assert_relative_eq!(integrate(&s, |x| x.powi(3), dt), 0.25, epsilon = 1e-12);
        assert_relative_eq!(s.iter().sum::<f64>(), 1.0, epsilon = 1e-12);
        // Simpson is far more accurate on a smooth integrand.
        let exact = 1.0 - (-1.0f64).exp();
        let f = |x: f64| (-x).exp();
        assert!((integrate(&s, f, dt) - exact).abs() < 1e-6);
        assert!((integrate(&t, f, dt) - exact).abs() > 1e-4);
    }

    #[test]
    fn simpson_rejects_even_counts() {
        assert!(simpson_weights(10, 0.1).is_err());
        assert!(simpson_weights(1, 0.1).is_err());
        assert_eq!(trapezoid_weights(1, 0.5), vec![0.5]);
        assert!(trapezoid_weights(0, 0.5).is_empty());
    }
}
