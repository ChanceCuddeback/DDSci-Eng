//! Activation (transfer) functions, Eq. 6.11, plus the radial basis and softmax
//! functions used in Sections 6.5–6.6.

use skeg_lab_core::{Mat, MatRef};

/// An activation function `f` applied after a layer's affine map, `a = f(z)`.
///
/// MATLAB's names are given in parentheses; the Lorenz network of Code 6.8 uses
/// `logsig`, `radbas` and `purelin`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Activation {
    /// `f(x) = x` (Eq. 6.11a) (MATLAB `purelin`).
    #[default]
    Linear,
    /// `f(x) = 0` for `x ≤ 0`, `1` for `x > 0` (Eq. 6.11b) (MATLAB `hardlim`). Its derivative
    /// is zero almost everywhere, so gradient descent cannot train through it; it is
    /// here for completeness and plotting.
    Step,
    /// Logistic (soft step) `f(x) = 1 / (1 + e^{−x})` (Eq. 6.11c) (MATLAB `logsig`).
    Logistic,
    /// `f(x) = tanh x` (Eq. 6.11d) (MATLAB `tansig`).
    Tanh,
    /// Rectified linear unit `f(x) = max(0, x)` (Eq. 6.11e) (MATLAB `poslin`). The derivative
    /// at 0 is taken as 0, as in TensorFlow.
    Relu,
    /// Radial basis `f(x) = e^{−x²}` (MATLAB `radbas`).
    Radbas,
    /// Softmax over each column, `a_i = e^{z_i} / Σ_j e^{z_j}`: turns a layer's
    /// outputs into class probabilities. Not element-wise.
    Softmax,
}

impl Activation {
    /// All element-wise activations, for plotting.
    pub const ELEMENTWISE: [Self; 6] = [
        Self::Linear,
        Self::Step,
        Self::Logistic,
        Self::Tanh,
        Self::Relu,
        Self::Radbas,
    ];

    /// MATLAB's name for the function (`softmax` has the same name there).
    pub fn matlab_name(self) -> &'static str {
        match self {
            Self::Linear => "purelin",
            Self::Step => "hardlim",
            Self::Logistic => "logsig",
            Self::Tanh => "tansig",
            Self::Relu => "poslin",
            Self::Radbas => "radbas",
            Self::Softmax => "softmax",
        }
    }

    /// `f(x)` for an element-wise activation.
    ///
    /// # Panics
    ///
    /// For [`Activation::Softmax`], which acts on whole columns: use [`Self::apply`].
    pub fn eval(self, x: f64) -> f64 {
        match self {
            Self::Linear => x,
            Self::Step => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Logistic => logistic(x),
            Self::Tanh => x.tanh(),
            Self::Relu => x.max(0.0),
            Self::Radbas => (-x * x).exp(),
            Self::Softmax => panic!("softmax is not element-wise; use apply()"),
        }
    }

    /// `f′(x)` for an element-wise activation.
    ///
    /// # Panics
    ///
    /// For [`Activation::Softmax`].
    pub fn derivative(self, x: f64) -> f64 {
        match self {
            Self::Linear => 1.0,
            Self::Step => 0.0,
            Self::Logistic => {
                let s = logistic(x);
                s * (1.0 - s)
            }
            Self::Tanh => 1.0 - x.tanh().powi(2),
            Self::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Radbas => -2.0 * x * (-x * x).exp(),
            Self::Softmax => panic!("softmax is not element-wise"),
        }
    }

    /// `A = f(Z)`, column by column for softmax.
    pub fn apply(self, z: MatRef<'_>) -> Mat {
        match self {
            Self::Softmax => {
                let mut a = z.to_owned();
                for j in 0..a.ncols() {
                    let m = (0..a.nrows()).fold(f64::NEG_INFINITY, |m, i| m.max(a[(i, j)]));
                    let mut s = 0.0;
                    for i in 0..a.nrows() {
                        a[(i, j)] = (a[(i, j)] - m).exp();
                        s += a[(i, j)];
                    }
                    for i in 0..a.nrows() {
                        a[(i, j)] /= s;
                    }
                }
                a
            }
            Self::Linear => z.to_owned(),
            f => Mat::from_fn(z.nrows(), z.ncols(), |i, j| f.eval(z[(i, j)])),
        }
    }

    /// Backpropagate through the activation: given `Z`, `A = f(Z)` and `∂L/∂A`,
    /// return `∂L/∂Z`. For softmax this applies the Jacobian
    /// `∂a_i/∂z_k = a_i (δ_ik − a_k)` column by column.
    pub fn backward(self, z: MatRef<'_>, a: MatRef<'_>, grad_a: MatRef<'_>) -> Mat {
        let (r, c) = (z.nrows(), z.ncols());
        match self {
            Self::Linear => grad_a.to_owned(),
            // Cheaper from the output than from the input.
            Self::Logistic => Mat::from_fn(r, c, |i, j| {
                let s = a[(i, j)];
                grad_a[(i, j)] * s * (1.0 - s)
            }),
            Self::Tanh => Mat::from_fn(r, c, |i, j| grad_a[(i, j)] * (1.0 - a[(i, j)].powi(2))),
            Self::Radbas => {
                Mat::from_fn(r, c, |i, j| grad_a[(i, j)] * -2.0 * z[(i, j)] * a[(i, j)])
            }
            Self::Softmax => {
                let mut g = Mat::zeros(r, c);
                for j in 0..c {
                    let dot: f64 = (0..r).map(|i| a[(i, j)] * grad_a[(i, j)]).sum();
                    for i in 0..r {
                        g[(i, j)] = a[(i, j)] * (grad_a[(i, j)] - dot);
                    }
                }
                g
            }
            f => Mat::from_fn(r, c, |i, j| grad_a[(i, j)] * f.derivative(z[(i, j)])),
        }
    }
}

/// `1 / (1 + e^{−x})`, written to avoid overflow for large negative `x`.
fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn derivatives_match_finite_differences() {
        let h = 1e-6;
        for f in Activation::ELEMENTWISE {
            if f == Activation::Step {
                continue;
            }
            for &x in &[-2.3, -0.7, 0.4, 1.9] {
                let fd = (f.eval(x + h) - f.eval(x - h)) / (2.0 * h);
                assert_abs_diff_eq!(f.derivative(x), fd, epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn backward_matches_finite_differences_for_every_activation() {
        let z = Mat::from_fn(4, 3, |i, j| 0.7 * i as f64 - 0.9 * j as f64 + 0.31);
        let w = Mat::from_fn(4, 3, |i, j| ((i * 3 + j) as f64).sin());
        // Scalar test function L = Σ w ⊙ f(Z).
        let loss = |f: Activation, z: &Mat| {
            let a = f.apply(z.as_ref());
            (0..4)
                .flat_map(|i| (0..3).map(move |j| (i, j)))
                .map(|(i, j)| w[(i, j)] * a[(i, j)])
                .sum::<f64>()
        };
        let all = [
            Activation::Linear,
            Activation::Logistic,
            Activation::Tanh,
            Activation::Relu,
            Activation::Radbas,
            Activation::Softmax,
        ];
        for f in all {
            let a = f.apply(z.as_ref());
            let g = f.backward(z.as_ref(), a.as_ref(), w.as_ref());
            let h = 1e-6;
            for i in 0..4 {
                for j in 0..3 {
                    let (mut zp, mut zm) = (z.clone(), z.clone());
                    zp[(i, j)] += h;
                    zm[(i, j)] -= h;
                    let fd = (loss(f, &zp) - loss(f, &zm)) / (2.0 * h);
                    assert_abs_diff_eq!(g[(i, j)], fd, epsilon = 1e-8);
                }
            }
        }
    }

    #[test]
    fn softmax_columns_sum_to_one_and_resist_overflow() {
        let z = Mat::from_fn(3, 2, |i, j| 1000.0 * (i + j) as f64);
        let a = Activation::Softmax.apply(z.as_ref());
        for j in 0..2 {
            let s: f64 = (0..3).map(|i| a[(i, j)]).sum();
            assert_abs_diff_eq!(s, 1.0, epsilon = 1e-15);
        }
        assert!(a[(2, 0)] > 0.999);
    }

    #[test]
    fn logistic_is_stable_and_symmetric() {
        assert_abs_diff_eq!(logistic(-800.0), 0.0);
        assert_abs_diff_eq!(logistic(800.0), 1.0);
        assert_abs_diff_eq!(logistic(1.3) + logistic(-1.3), 1.0, epsilon = 1e-15);
    }
}
