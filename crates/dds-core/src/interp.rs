//! Interpolation of 1-D data.
//!
//! [`CubicSpline`] reproduces `scipy.interpolate.CubicSpline` (and so
//! `interp1d(kind='cubic')`, which builds the same not-a-knot spline).

use crate::{Error, Result};

/// End condition of a [`CubicSpline`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplineBoundary {
    /// The third derivative is continuous across the second and second-to-last
    /// knots: SciPy's and MATLAB's default. Needs at least 4 points.
    #[default]
    NotAKnot,
    /// Zero second derivative at both ends. Needs at least 2 points.
    Natural,
}

/// A piecewise-cubic interpolant with continuous first and second derivatives.
///
/// Outside `[x_0, x_{n−1}]` it extrapolates with the end pieces' cubics.
#[derive(Clone, Debug, PartialEq)]
pub struct CubicSpline {
    x: Vec<f64>,
    /// Per interval `i`: `y_i + c[i][0] t + c[i][1] t² + c[i][2] t³` with `t = x − x_i`.
    y: Vec<f64>,
    c: Vec<[f64; 3]>,
}

impl CubicSpline {
    /// Spline through `(x_i, y_i)` with the given end conditions.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] if `x` and `y` differ in length or there are too few
    /// points for `boundary`; [`Error::InvalidArgument`] if `x` is not strictly
    /// increasing or any value is not finite.
    pub fn new(x: &[f64], y: &[f64], boundary: SplineBoundary) -> Result<Self> {
        let n = x.len();
        if y.len() != n {
            return Err(Error::Dimension(format!(
                "x has {n} points, y has {}",
                y.len()
            )));
        }
        let min = match boundary {
            SplineBoundary::NotAKnot => 4,
            SplineBoundary::Natural => 2,
        };
        if n < min {
            return Err(Error::Dimension(format!(
                "{boundary:?} spline needs at least {min} points, got {n}"
            )));
        }
        if x.iter().chain(y).any(|v| !v.is_finite()) {
            return Err(Error::InvalidArgument("non-finite data".into()));
        }
        if x.windows(2).any(|w| w[1] <= w[0]) {
            return Err(Error::InvalidArgument(
                "x must be strictly increasing".into(),
            ));
        }

        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let slope: Vec<f64> = y
            .windows(2)
            .zip(&h)
            .map(|(w, h)| (w[1] - w[0]) / h)
            .collect();

        // Tridiagonal system for the knot slopes s_i (SciPy's formulation):
        // row i has sub[i] s_{i−1} + diag[i] s_i + sup[i] s_{i+1} = rhs[i].
        let (mut sub, mut diag, mut sup, mut rhs) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 1..n - 1 {
            sub[i] = h[i];
            diag[i] = 2.0 * (h[i - 1] + h[i]);
            sup[i] = h[i - 1];
            rhs[i] = 3.0 * (h[i] * slope[i - 1] + h[i - 1] * slope[i]);
        }
        match boundary {
            SplineBoundary::NotAKnot => {
                let d = x[2] - x[0];
                diag[0] = h[1];
                sup[0] = d;
                rhs[0] = ((h[0] + 2.0 * d) * h[1] * slope[0] + h[0] * h[0] * slope[1]) / d;
                let (m, d) = (n - 1, x[n - 1] - x[n - 3]);
                diag[m] = h[m - 2];
                sub[m] = d;
                rhs[m] = (h[m - 1] * h[m - 1] * slope[m - 2]
                    + (2.0 * d + h[m - 1]) * h[m - 2] * slope[m - 1])
                    / d;
            }
            SplineBoundary::Natural => {
                diag[0] = 2.0;
                sup[0] = 1.0;
                rhs[0] = 3.0 * slope[0];
                diag[n - 1] = 2.0;
                sub[n - 1] = 1.0;
                rhs[n - 1] = 3.0 * slope[n - 2];
            }
        }
        let s = solve_tridiagonal(&sub, &mut diag, &sup, &mut rhs);

        let c = (0..n - 1)
            .map(|i| {
                let t = (s[i] + s[i + 1] - 2.0 * slope[i]) / h[i];
                [s[i], (slope[i] - s[i]) / h[i] - t, t / h[i]]
            })
            .collect();
        Ok(Self {
            x: x.to_vec(),
            y: y.to_vec(),
            c,
        })
    }

    /// Knots `x_0 < … < x_{n−1}`.
    pub fn knots(&self) -> &[f64] {
        &self.x
    }

    /// Value at `x`.
    pub fn eval(&self, x: f64) -> f64 {
        let i = self.interval(x);
        let t = x - self.x[i];
        let [c1, c2, c3] = self.c[i];
        self.y[i] + t * (c1 + t * (c2 + t * c3))
    }

    /// First derivative at `x`.
    pub fn derivative(&self, x: f64) -> f64 {
        let i = self.interval(x);
        let t = x - self.x[i];
        let [c1, c2, c3] = self.c[i];
        c1 + t * (2.0 * c2 + 3.0 * t * c3)
    }

    /// Values at each of `xs`.
    pub fn eval_many(&self, xs: &[f64]) -> Vec<f64> {
        xs.iter().map(|&x| self.eval(x)).collect()
    }

    /// Index of the piece used at `x` (end pieces cover the extrapolation range).
    fn interval(&self, x: f64) -> usize {
        self.x
            .partition_point(|&k| k <= x)
            .saturating_sub(1)
            .min(self.c.len() - 1)
    }
}

/// Thomas algorithm. Overwrites `diag` and `rhs`; returns the solution.
fn solve_tridiagonal(sub: &[f64], diag: &mut [f64], sup: &[f64], rhs: &mut [f64]) -> Vec<f64> {
    let n = diag.len();
    for i in 1..n {
        let w = sub[i] / diag[i - 1];
        diag[i] -= w * sup[i - 1];
        rhs[i] -= w * rhs[i - 1];
    }
    let mut s = vec![0.0; n];
    s[n - 1] = rhs[n - 1] / diag[n - 1];
    for i in (0..n - 1).rev() {
        s[i] = (rhs[i] - sup[i] * s[i + 1]) / diag[i];
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn reproduces_cubics_exactly() {
        // Not-a-knot reproduces any cubic, even on an uneven grid.
        let x = [0.0, 0.3, 1.0, 1.4, 2.5, 3.0];
        let p = |t: f64| 1.0 - 2.0 * t + 0.5 * t * t + 0.25 * t * t * t;
        let y: Vec<f64> = x.iter().map(|&t| p(t)).collect();
        let s = CubicSpline::new(&x, &y, SplineBoundary::NotAKnot).unwrap();
        for t in [-0.5, 0.1, 0.7, 1.2, 2.0, 2.9, 3.5] {
            assert_relative_eq!(s.eval(t), p(t), epsilon = 1e-12);
            let dp = -2.0 + t + 0.75 * t * t;
            assert_relative_eq!(s.derivative(t), dp, epsilon = 1e-11);
        }
    }

    #[test]
    fn natural_spline_interpolates_with_zero_end_curvature() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [0.0, 1.0, 0.0, 1.0];
        let s = CubicSpline::new(&x, &y, SplineBoundary::Natural).unwrap();
        for (xi, yi) in x.iter().zip(&y) {
            assert_relative_eq!(s.eval(*xi), *yi, epsilon = 1e-14);
        }
        assert_relative_eq!(s.c[0][1], 0.0, epsilon = 1e-14);
        // Second derivative at the right end: 2 c2 + 6 c3 h of the last piece.
        let [_, c2, c3] = s.c[2];
        assert_relative_eq!(2.0 * c2 + 6.0 * c3, 0.0, epsilon = 1e-12);
    }

    #[test]
    fn rejects_bad_input() {
        let nak = SplineBoundary::NotAKnot;
        assert!(CubicSpline::new(&[0.0, 1.0, 2.0], &[0.0; 3], nak).is_err());
        assert!(CubicSpline::new(&[0.0, 1.0, 1.0, 2.0], &[0.0; 4], nak).is_err());
        assert!(CubicSpline::new(&[0.0, 1.0], &[0.0], SplineBoundary::Natural).is_err());
    }
}
