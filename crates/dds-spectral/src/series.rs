//! Fourier series of sampled periodic functions (Section 2.1).
//!
//! Coefficients are inner products with sines and cosines, evaluated as Riemann sums
//! on the sample grid, exactly as the book does (Eqs. 2.5–2.6 discretized).

use std::f64::consts::PI;

/// Fourier series coefficients `a_0..a_K`, `b_0..b_K` of a function with period `P`:
///
/// `f(x) ≈ a_0/2 + Σ_{k=1}^{K} a_k cos(2πkx/P) + b_k sin(2πkx/P)`,
///
/// with `a_k = (2/P) ⟨f, cos(2πkx/P)⟩` and `b_k = (2/P) ⟨f, sin(2πkx/P)⟩`.
#[derive(Clone, Debug, PartialEq)]
pub struct FourierSeries {
    /// Period `P`.
    pub period: f64,
    /// Cosine coefficients `a_0..=a_K` (`a_0` is twice the mean).
    pub a: Vec<f64>,
    /// Sine coefficients `b_0..=b_K` (`b_0` is always 0).
    pub b: Vec<f64>,
}

impl FourierSeries {
    /// Coefficients up to order `kmax` from samples `f` on the uniform grid `x`
    /// (spacing taken from `x[1] − x[0]`), with each inner product approximated by
    /// `Σ f(x_j) g(x_j) Δx`.
    ///
    /// The grid should span one period; it need not start at 0.
    ///
    /// # Panics
    ///
    /// If `x` and `f` differ in length or have fewer than two samples.
    pub fn from_samples(x: &[f64], f: &[f64], period: f64, kmax: usize) -> Self {
        assert_eq!(x.len(), f.len(), "x and f lengths differ");
        assert!(x.len() >= 2, "need at least two samples");
        let dx = x[1] - x[0];
        let scale = 2.0 / period * dx;
        let (a, b) = (0..=kmax)
            .map(|k| {
                let w = 2.0 * PI * k as f64 / period;
                x.iter().zip(f).fold((0.0, 0.0), |(ac, bc), (&xj, &fj)| {
                    (ac + fj * (w * xj).cos(), bc + fj * (w * xj).sin())
                })
            })
            .map(|(ac, bc)| (ac * scale, bc * scale))
            .unzip();
        Self { period, a, b }
    }

    /// Highest order `K` available.
    pub fn order(&self) -> usize {
        self.a.len() - 1
    }

    /// The truncated series `a_0/2 + Σ_{k=1}^{K} …` evaluated at `x`.
    ///
    /// # Panics
    ///
    /// If `terms` exceeds [`order`](Self::order).
    pub fn partial_sum(&self, x: &[f64], terms: usize) -> Vec<f64> {
        assert!(
            terms <= self.order(),
            "only {} terms available",
            self.order()
        );
        x.iter()
            .map(|&xj| {
                (1..=terms).fold(self.a[0] / 2.0, |s, k| {
                    let w = 2.0 * PI * k as f64 / self.period;
                    s + self.a[k] * (w * xj).cos() + self.b[k] * (w * xj).sin()
                })
            })
            .collect()
    }

    /// Relative L² error `‖f − f_K‖ / ‖f‖` of every partial sum `K = 0..=order`
    /// against the samples `f` on `x` (the book's convergence plot).
    pub fn truncation_errors(&self, x: &[f64], f: &[f64]) -> Vec<f64> {
        let norm_f = f.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut approx = vec![self.a[0] / 2.0; x.len()];
        let mut errs = Vec::with_capacity(self.a.len());
        for k in 0..=self.order() {
            if k > 0 {
                let w = 2.0 * PI * k as f64 / self.period;
                for (s, &xj) in approx.iter_mut().zip(x) {
                    *s += self.a[k] * (w * xj).cos() + self.b[k] * (w * xj).sin();
                }
            }
            let e = f
                .iter()
                .zip(&approx)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            errs.push(e / norm_f);
        }
        errs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn recovers_trigonometric_polynomial() {
        let p = 3.0;
        let n = 600;
        let x: Vec<f64> = (0..n).map(|i| p * f64::from(i) / f64::from(n)).collect();
        let w = 2.0 * PI / p;
        let f: Vec<f64> = x
            .iter()
            .map(|t| 0.5 + 2.0 * (w * t).cos() - 0.7 * (3.0 * w * t).sin())
            .collect();
        let fs = FourierSeries::from_samples(&x, &f, p, 5);
        assert_relative_eq!(fs.a[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(fs.a[1], 2.0, epsilon = 1e-12);
        assert_relative_eq!(fs.b[3], -0.7, epsilon = 1e-12);
        assert_relative_eq!(fs.a[2], 0.0, epsilon = 1e-12);
        let errs = fs.truncation_errors(&x, &f);
        assert!(errs[3] < 1e-12 && errs[2] > 0.1);
        let s = fs.partial_sum(&x, 3);
        for (a, b) in s.iter().zip(&f) {
            assert_relative_eq!(a, b, epsilon = 1e-12);
        }
    }
}
