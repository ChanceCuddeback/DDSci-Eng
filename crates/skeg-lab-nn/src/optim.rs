//! First-order optimizers: (stochastic) gradient descent with optional momentum, and
//! Adam. The update rules match Keras' `SGD` and `Adam`, so one step from the same
//! weights and gradients gives the same result to round-off.
//!
//! Whether descent is full-batch or stochastic is decided by the training loop
//! ([`FitOptions::batch_size`](crate::FitOptions::batch_size)), not by the optimizer.

use skeg_lab_core::Mat;

/// Updates parameters from their gradients.
///
/// A step visits every parameter matrix in a fixed order: [`Optimizer::begin_step`]
/// once, then [`Optimizer::update`] for each parameter with its index in that order,
/// which lets stateful optimizers keep one buffer per parameter.
pub trait Optimizer {
    /// Called once before the parameters of a step are updated.
    fn begin_step(&mut self) {}
    /// Update parameter number `index` from its gradient.
    fn update(&mut self, index: usize, param: &mut Mat, grad: &Mat);
}

/// Gradient descent `w ← w − δ ∇L` (Eqs. 6.21, 6.29–6.30; the book's update 6.16
/// prints `+δ`, a sign typo), optionally with heavy-ball momentum
/// `v ← μ v − δ ∇L, w ← w + v` (Keras' `SGD`, MATLAB's `sgdm`).
#[derive(Clone, Debug)]
pub struct Sgd {
    /// Learning rate `δ`.
    pub learning_rate: f64,
    /// Momentum `μ` (0 for plain gradient descent).
    pub momentum: f64,
    velocity: Vec<Mat>,
}

impl Sgd {
    /// Plain gradient descent with learning rate `δ`.
    pub fn new(learning_rate: f64) -> Self {
        Self::with_momentum(learning_rate, 0.0)
    }

    /// Gradient descent with momentum `μ` (MATLAB's `sgdm` uses `δ = 0.01, μ = 0.9`).
    pub fn with_momentum(learning_rate: f64, momentum: f64) -> Self {
        Self {
            learning_rate,
            momentum,
            velocity: Vec::new(),
        }
    }
}

/// The per-parameter buffer `index`, created as zeros of `like`'s shape on first use.
fn buffer<'a>(buffers: &'a mut Vec<Mat>, index: usize, like: &Mat) -> &'a mut Mat {
    while buffers.len() <= index {
        buffers.push(Mat::zeros(0, 0));
    }
    let b = &mut buffers[index];
    if b.nrows() != like.nrows() || b.ncols() != like.ncols() {
        *b = Mat::zeros(like.nrows(), like.ncols());
    }
    b
}

/// Apply `op(param, grad, extra buffers...)` entry by entry.
fn for_each(param: &mut Mat, grad: &Mat, mut op: impl FnMut(usize, usize, &mut f64, f64)) {
    for j in 0..param.ncols() {
        for i in 0..param.nrows() {
            op(i, j, &mut param[(i, j)], grad[(i, j)]);
        }
    }
}

impl Optimizer for Sgd {
    fn update(&mut self, index: usize, param: &mut Mat, grad: &Mat) {
        let lr = self.learning_rate;
        if self.momentum == 0.0 {
            for_each(param, grad, |_, _, w, g| *w -= lr * g);
            return;
        }
        let mu = self.momentum;
        let v = buffer(&mut self.velocity, index, param);
        for_each(param, grad, |i, j, w, g| {
            let vij = &mut v[(i, j)];
            *vij = mu * *vij - lr * g;
            *w += *vij;
        });
    }
}

/// Adam (Kingma & Ba 2015) in the form of their Sec. 2 and Keras:
/// `m ← β₁ m + (1 − β₁) g`, `v ← β₂ v + (1 − β₂) g²`,
/// `w ← w − δ_t m / (√v + ε)` with `δ_t = δ √(1 − β₂ᵗ) / (1 − β₁ᵗ)`.
#[derive(Clone, Debug)]
pub struct Adam {
    /// Learning rate `δ` (Keras' default 0.001).
    pub learning_rate: f64,
    /// First-moment decay `β₁` (0.9).
    pub beta1: f64,
    /// Second-moment decay `β₂` (0.999).
    pub beta2: f64,
    /// `ε` (Keras' default `10⁻⁷`).
    pub epsilon: f64,
    t: i32,
    m: Vec<Mat>,
    v: Vec<Mat>,
}

impl Adam {
    /// Adam with Keras' defaults and learning rate `δ`.
    pub fn new(learning_rate: f64) -> Self {
        Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-7,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    /// Steps taken so far.
    pub fn steps(&self) -> i32 {
        self.t
    }
}

impl Optimizer for Adam {
    fn begin_step(&mut self) {
        self.t += 1;
    }

    fn update(&mut self, index: usize, param: &mut Mat, grad: &Mat) {
        let (b1, b2, eps) = (self.beta1, self.beta2, self.epsilon);
        let t = self.t.max(1);
        let lr = self.learning_rate * (1.0 - b2.powi(t)).sqrt() / (1.0 - b1.powi(t));
        let m = buffer(&mut self.m, index, param);
        let v = buffer(&mut self.v, index, param);
        for_each(param, grad, |i, j, w, g| {
            let (mij, vij) = (&mut m[(i, j)], &mut v[(i, j)]);
            *mij = b1 * *mij + (1.0 - b1) * g;
            *vij = b2 * *vij + (1.0 - b2) * g * g;
            *w -= lr * *mij / (vij.sqrt() + eps);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    /// Minimize `½ (w − 3)²` with each optimizer.
    fn run(opt: &mut dyn Optimizer, steps: usize) -> f64 {
        let mut w = Mat::zeros(1, 1);
        for _ in 0..steps {
            let g = Mat::from_fn(1, 1, |_, _| w[(0, 0)] - 3.0);
            opt.begin_step();
            opt.update(0, &mut w, &g);
        }
        w[(0, 0)]
    }

    #[test]
    fn all_optimizers_converge_on_a_quadratic() {
        assert_abs_diff_eq!(run(&mut Sgd::new(0.1), 300), 3.0, epsilon = 1e-9);
        assert_abs_diff_eq!(
            run(&mut Sgd::with_momentum(0.05, 0.9), 600),
            3.0,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(run(&mut Adam::new(0.05), 2000), 3.0, epsilon = 1e-4);
    }

    #[test]
    fn first_adam_step_has_length_learning_rate() {
        // With bias correction the first step is δ·g/(|g| + ε̂) ≈ δ in each coordinate.
        let mut adam = Adam::new(0.01);
        let mut w = Mat::zeros(2, 1);
        let g = Mat::from_fn(2, 1, |i, _| if i == 0 { 5.0 } else { -0.2 });
        adam.begin_step();
        adam.update(0, &mut w, &g);
        assert_abs_diff_eq!(w[(0, 0)], -0.01, epsilon = 1e-7);
        assert_abs_diff_eq!(w[(1, 0)], 0.01, epsilon = 1e-6);
    }

    #[test]
    fn momentum_matches_hand_computation() {
        let mut opt = Sgd::with_momentum(0.1, 0.5);
        let mut w = Mat::zeros(1, 1);
        let g = Mat::from_fn(1, 1, |_, _| 1.0);
        opt.update(0, &mut w, &g); // v = −0.1, w = −0.1
        opt.update(0, &mut w, &g); // v = −0.15, w = −0.25
        assert_abs_diff_eq!(w[(0, 0)], -0.25, epsilon = 1e-15);
    }
}
