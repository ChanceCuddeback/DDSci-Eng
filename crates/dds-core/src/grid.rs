//! Grid construction, mirroring the MATLAB/NumPy helpers used in the book.

use crate::Mat;

/// `n` evenly spaced points from `start` to `end`, inclusive (like `np.linspace`).
pub fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    match n {
        0 => vec![],
        1 => vec![start],
        _ => {
            let step = (end - start) / (n - 1) as f64;
            (0..n).map(|i| start + step * i as f64).collect()
        }
    }
}

/// `n` points from `10^start` to `10^end`, evenly spaced in log10, inclusive
/// (like `np.logspace` and MATLAB's `logspace`).
pub fn logspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    linspace(start, end, n)
        .into_iter()
        .map(|e| 10f64.powf(e))
        .collect()
}

/// Points from `start` up to (not including) `end` with spacing `step` (like `np.arange`).
///
/// # Panics
///
/// If `step` is zero.
pub fn arange(start: f64, end: f64, step: f64) -> Vec<f64> {
    assert!(step != 0.0, "step must be non-zero");
    let n = ((end - start) / step).ceil().max(0.0) as usize;
    // NumPy's fill rule, so grids match the notebooks bit for bit: the first two
    // values are `start` and `start + step`; later ones use the step actually
    // realized between them, `(start + step) − start`.
    let second = start + step;
    let delta = second - start;
    (0..n)
        .map(|i| match i {
            0 => start,
            1 => second,
            _ => start + i as f64 * delta,
        })
        .collect()
}

/// 2-D coordinate matrices `(X, Y)` with `X[(i, j)] = x[j]` and `Y[(i, j)] = y[i]`
/// (NumPy's default `indexing="xy"`).
pub fn meshgrid(x: &[f64], y: &[f64]) -> (Mat, Mat) {
    let xx = Mat::from_fn(y.len(), x.len(), |_, j| x[j]);
    let yy = Mat::from_fn(y.len(), x.len(), |i, _| y[i]);
    (xx, yy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn linspace_endpoints() {
        let v = linspace(0.0, 1.0, 11);
        assert_eq!(v.len(), 11);
        assert_relative_eq!(v[0], 0.0);
        assert_relative_eq!(v[10], 1.0);
        assert_relative_eq!(v[3], 0.3, epsilon = 1e-12);
    }

    #[test]
    fn logspace_decades() {
        let v = logspace(-1.0, 2.0, 4);
        for (got, want) in v.iter().zip([0.1, 1.0, 10.0, 100.0]) {
            assert_relative_eq!(*got, want, max_relative = 1e-14);
        }
    }

    #[test]
    fn arange_excludes_end() {
        assert_eq!(arange(0.0, 1.0, 0.25), vec![0.0, 0.25, 0.5, 0.75]);
    }

    #[test]
    fn meshgrid_shape() {
        let (x, y) = meshgrid(&[1.0, 2.0, 3.0], &[10.0, 20.0]);
        assert_eq!((x.nrows(), x.ncols()), (2, 3));
        assert_relative_eq!(x[(1, 2)], 3.0);
        assert_relative_eq!(y[(1, 2)], 20.0);
    }
}
