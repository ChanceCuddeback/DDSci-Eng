//! Gauss–Hermite functions: the eigenmodes of the quantum harmonic oscillator
//! (Eqs. 11.25–11.26).

use skeg_lab_core::Mat;

/// The first `count` normalized Gauss–Hermite functions at the points `x`, as
/// columns (`x.len() × count`):
///
/// ```text
/// ψ_k(x) = (2ᵏ k! √π)^{-1/2} e^{−x²/2} H_k(x),
/// ```
///
/// the eigenfunctions of `−½ ψ'' + ½ x² ψ = (k + ½) ψ` (Eq. 11.25), orthonormal in
/// `L²(ℝ)`. Evaluated with the three-term recurrence
/// `ψ_{k+1} = √(2/(k+1)) x ψ_k − √(k/(k+1)) ψ_{k−1}`, which stays finite where the
/// explicit polynomial and factorial would overflow.
pub fn gauss_hermite(count: usize, x: &[f64]) -> Mat {
    let mut out = Mat::zeros(x.len(), count);
    for (i, &xi) in x.iter().enumerate() {
        let mut prev = 0.0;
        let mut cur = std::f64::consts::PI.powf(-0.25) * (-0.5 * xi * xi).exp();
        for k in 0..count {
            out[(i, k)] = cur;
            let kf = k as f64;
            let next = (2.0 / (kf + 1.0)).sqrt() * xi * cur - (kf / (kf + 1.0)).sqrt() * prev;
            prev = cur;
            cur = next;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn matches_explicit_hermite_polynomials() {
        // The notebook's H_0..H_4 with (2^k k! √π)^{-1/2} normalization.
        let x = [-1.3, 0.0, 0.4, 2.1];
        let g = gauss_hermite(5, &x);
        let fact = [1.0, 1.0, 2.0, 6.0, 24.0];
        for (i, &v) in x.iter().enumerate() {
            let h = [
                1.0,
                2.0 * v,
                4.0 * v * v - 2.0,
                8.0 * v.powi(3) - 12.0 * v,
                16.0 * v.powi(4) - 48.0 * v * v + 12.0,
            ];
            for k in 0..5 {
                let c = 1.0 / (2f64.powf(k as f64) * fact[k] * std::f64::consts::PI.sqrt()).sqrt();
                assert_relative_eq!(g[(i, k)], c * (-0.5 * v * v).exp() * h[k], epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn orthonormal_on_a_fine_grid() {
        let dx = 0.01;
        let x: Vec<f64> = (0..2001).map(|i| -10.0 + dx * f64::from(i)).collect();
        let g = gauss_hermite(8, &x);
        let gram = g.transpose() * &g;
        for i in 0..8 {
            for j in 0..8 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert_relative_eq!(gram[(i, j)] * dx, want, epsilon = 1e-10);
            }
        }
    }
}
