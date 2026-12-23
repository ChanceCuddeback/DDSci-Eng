//! Summary statistics, histograms and trapezoidal integration, with `NumPy` semantics.

/// Arithmetic mean (`np.mean`); NaN for no values.
pub fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let (sum, n) = values
        .into_iter()
        .fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    if n == 0 { f64::NAN } else { sum / n as f64 }
}

/// Median (`np.median`): the middle value, or the mean of the two middle values
/// for an even count; NaN for no values.
pub fn median(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = values.into_iter().collect();
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    v.sort_unstable_by(f64::total_cmp);
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Trapezoidal-rule integral of samples `y` at abscissae `x` (`np.trapezoid(y, x)`).
///
/// # Panics
///
/// If `x` and `y` have different lengths.
pub fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "x and y lengths differ");
    x.windows(2)
        .zip(y.windows(2))
        .map(|(xw, yw)| (xw[1] - xw[0]) * (yw[0] + yw[1]) / 2.0)
        .sum()
}

/// Trapezoidal-rule quadrature weights `w` for abscissae `x`, so that
/// `Σ wᵢ yᵢ` equals [`trapezoid`]`(y, x)`: half the neighbouring spacing at each end,
/// the average of the two neighbouring spacings inside. Fewer than two points give
/// zero weights.
pub fn trapezoid_weights(x: &[f64]) -> Vec<f64> {
    let mut w = vec![0.0; x.len()];
    for (k, xw) in x.windows(2).enumerate() {
        let h = 0.5 * (xw[1] - xw[0]);
        w[k] += h;
        w[k + 1] += h;
    }
    w
}

/// Counts of `values` in the bins between consecutive `edges` (`np.histogram(values,
/// bins=edges)[0]`): bins are half-open `[e_k, e_{k+1})` except the last, which also
/// includes its right edge. Values outside the edges are ignored.
///
/// # Panics
///
/// If fewer than two edges are given or they are not increasing.
pub fn histogram(values: impl IntoIterator<Item = f64>, edges: &[f64]) -> Vec<f64> {
    assert!(edges.len() >= 2, "need at least two edges");
    assert!(
        edges.windows(2).all(|w| w[0] < w[1]),
        "edges must be increasing"
    );
    let nbins = edges.len() - 1;
    let last = edges[nbins];
    let mut counts = vec![0.0; nbins];
    for v in values {
        if v < edges[0] || v > last || v.is_nan() {
            continue;
        }
        // First edge greater than v, minus one; v == last goes in the final bin.
        let k = edges
            .partition_point(|&e| e <= v)
            .saturating_sub(1)
            .min(nbins - 1);
        counts[k] += 1.0;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn matches_numpy() {
        assert_relative_eq!(mean([1.0, 2.0, 6.0]), 3.0);
        assert_relative_eq!(median([3.0, 1.0, 2.0]), 2.0);
        assert_relative_eq!(median([4.0, 1.0, 3.0, 2.0]), 2.5);
        assert!(mean(std::iter::empty()).is_nan());
        assert!(median(Vec::new()).is_nan());
    }

    #[test]
    fn trapezoid_weights_reproduce_trapezoid() {
        let x = [0.0, 0.1, 0.3, 0.6, 1.0];
        let y: Vec<f64> = x.iter().map(|t: &f64| t.sin() + t * t).collect();
        let w = trapezoid_weights(&x);
        let s: f64 = w.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert_relative_eq!(s, trapezoid(&y, &x), epsilon = 1e-15);
        assert_eq!(trapezoid_weights(&[1.0]), vec![0.0]);
    }

    #[test]
    fn trapezoid_is_exact_for_lines() {
        let x = [0.0, 0.5, 2.0];
        let y: Vec<f64> = x.iter().map(|v| 3.0 * v + 1.0).collect();
        assert_relative_eq!(trapezoid(&y, &x), 8.0);
    }

    #[test]
    fn histogram_matches_numpy_edges() {
        let edges = [0.0, 1.0, 2.0, 3.0];
        let counts = histogram([0.0, 0.5, 1.0, 2.999, 3.0, 3.5, -0.1], &edges);
        assert_eq!(counts, [2.0, 1.0, 2.0]);
    }
}
