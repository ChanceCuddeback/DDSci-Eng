//! Summary statistics of samples, with `NumPy` semantics.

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
}
