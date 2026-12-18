//! Optimal hard threshold for singular values (Gavish & Donoho, 2014), Section 1.7.

/// Approximate `ω(β)` for unknown noise level, where `β = min(n,m)/max(n,m)`.
pub fn omega(beta: f64) -> f64 {
    0.56 * beta.powi(3) - 0.95 * beta.powi(2) + 1.82 * beta + 1.43
}

/// `λ(β)` for known noise level.
pub fn lambda(beta: f64) -> f64 {
    let b = beta;
    (2.0 * (b + 1.0) + 8.0 * b / ((b + 1.0) + (b * b + 14.0 * b + 1.0).sqrt())).sqrt()
}

/// Hard threshold `τ` for the singular values `s` of an `n × m` matrix.
///
/// * `noise_sigma = Some(γ)`: noise level known, `τ = λ(β) √n γ` with `n` the long side.
/// * `None`: noise unknown, `τ = ω(β) σ_med`.
pub fn optimal_threshold(s: &[f64], nrows: usize, ncols: usize, noise_sigma: Option<f64>) -> f64 {
    let (short, long) = (nrows.min(ncols) as f64, nrows.max(ncols) as f64);
    let beta = short / long;
    match noise_sigma {
        Some(g) => lambda(beta) * long.sqrt() * g,
        None => omega(beta) * median(s),
    }
}

/// Number of singular values above [`optimal_threshold`].
pub fn optimal_rank(s: &[f64], nrows: usize, ncols: usize, noise_sigma: Option<f64>) -> usize {
    let tau = optimal_threshold(s, nrows, ncols, noise_sigma);
    s.iter().filter(|&&x| x > tau).count()
}

fn median(s: &[f64]) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut v = s.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn square_matrix_constants() {
        // Values quoted in the book for β = 1.
        assert_relative_eq!(lambda(1.0), 4.0 / 3.0_f64.sqrt(), epsilon = 1e-12);
        assert_relative_eq!(omega(1.0), 2.86, epsilon = 1e-12);
    }
}
