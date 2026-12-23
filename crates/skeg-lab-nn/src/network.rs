//! [`Sequential`] networks: forward pass, backpropagation, and a mini-batch
//! training loop.

use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::data::select_columns;
use crate::layer::Layer;
use crate::loss::Loss;
use crate::optim::Optimizer;
use crate::rng::Rng;

/// Batches larger than this are processed in chunks by
/// [`Sequential::loss_and_grad`].
pub const CHUNK: usize = 1024;

/// A stack of layers applied in order, `y = f_M(A_M, … f_2(A_2, f_1(A_1, x)))`
/// (Eq. 6.6).
#[derive(Clone, Debug, Default)]
pub struct Sequential {
    layers: Vec<Layer>,
}

/// Settings for [`Sequential::fit`].
#[derive(Clone, Copy, Debug)]
pub struct FitOptions<'a> {
    /// Objective.
    pub loss: Loss,
    /// Passes over the training data.
    pub epochs: usize,
    /// Samples per gradient step; `None` is full-batch gradient descent, `Some(1)`
    /// the single-sample SGD of Eq. 6.29 and `Some(p)` the batch version (6.30).
    pub batch_size: Option<usize>,
    /// Reshuffle the samples before every epoch (Keras' default).
    pub shuffle: bool,
    /// Held-out `(inputs, targets)` whose loss is recorded after each epoch.
    pub validation: Option<(MatRef<'a>, MatRef<'a>)>,
    /// With validation data: stop after this many epochs without a lower
    /// validation loss and restore the best weights (MATLAB's `max_fail`, 6 by
    /// default there).
    pub patience: Option<usize>,
}

impl Default for FitOptions<'_> {
    fn default() -> Self {
        Self {
            loss: Loss::Mse,
            epochs: 10,
            batch_size: Some(32),
            shuffle: true,
            validation: None,
            patience: None,
        }
    }
}

/// Losses recorded by [`Sequential::fit`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct History {
    /// Mean training loss of each epoch: the average over its mini-batches,
    /// weighted by batch size, each evaluated just before its update (what Keras
    /// reports).
    pub train_loss: Vec<f64>,
    /// Validation loss after each epoch (empty without validation data).
    pub validation_loss: Vec<f64>,
    /// With early stopping, the epoch (0-based) whose weights were kept.
    pub best_epoch: Option<usize>,
}

impl Sequential {
    /// An empty network.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a layer.
    ///
    /// # Panics
    ///
    /// If its input size differs from the previous layer's output size.
    pub fn push(&mut self, layer: impl Into<Layer>) {
        let layer = layer.into();
        if let Some(last) = self.layers.last() {
            assert_eq!(
                last.output_size(),
                layer.input_size(),
                "layer {} expects {} inputs but the previous layer has {} outputs",
                self.layers.len(),
                layer.input_size(),
                last.output_size()
            );
        }
        self.layers.push(layer);
    }

    /// Builder form of [`Sequential::push`].
    ///
    /// # Panics
    ///
    /// As [`Sequential::push`].
    #[must_use]
    pub fn with(mut self, layer: impl Into<Layer>) -> Self {
        self.push(layer);
        self
    }

    /// The layers.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// The layers, mutably (to set weights by hand).
    pub fn layers_mut(&mut self) -> &mut [Layer] {
        &mut self.layers
    }

    /// Inputs per sample (0 for an empty network).
    pub fn input_size(&self) -> usize {
        self.layers.first().map_or(0, Layer::input_size)
    }

    /// Outputs per sample (0 for an empty network).
    pub fn output_size(&self) -> usize {
        self.layers.last().map_or(0, Layer::output_size)
    }

    /// Outputs for a batch `x` (`inputs × samples`).
    ///
    /// # Panics
    ///
    /// If `x` has the wrong number of rows.
    pub fn predict(&self, x: MatRef<'_>) -> Mat {
        let mut a = x.to_owned();
        for l in &self.layers {
            a = l.infer(a.as_ref());
        }
        a
    }

    /// Forward pass that caches intermediate values for [`Sequential::backward`].
    ///
    /// # Panics
    ///
    /// If `x` has the wrong number of rows.
    pub fn forward(&mut self, x: MatRef<'_>) -> Mat {
        let mut a = x.to_owned();
        for l in &mut self.layers {
            a = l.forward(a.as_ref());
        }
        a
    }

    /// Backpropagation: from `∂L/∂y` for the last forward batch, store every
    /// parameter gradient (the chain rule of Eq. 6.20 applied layer by layer) and
    /// return `∂L/∂x`.
    ///
    /// # Panics
    ///
    /// If called before [`Sequential::forward`] or with a batch of another size.
    pub fn backward(&mut self, grad: MatRef<'_>) -> Mat {
        let mut g = grad.to_owned();
        for l in self.layers.iter_mut().rev() {
            g = l.backward(g.as_ref());
        }
        g
    }

    /// Loss on a batch.
    ///
    /// # Panics
    ///
    /// If the shapes of `x` or `t` do not fit the network.
    pub fn loss(&self, x: MatRef<'_>, t: MatRef<'_>, loss: Loss) -> f64 {
        loss.value(self.predict(x).as_ref(), t)
    }

    /// Loss on a batch, with all parameter gradients stored in the layers (read them
    /// with [`Sequential::gradient`]).
    ///
    /// Batches of more than [`CHUNK`] samples are processed [`CHUNK`] columns at a
    /// time and the chunk losses and gradients combined with weights `n_chunk / N`.
    /// Both losses are means over samples, so this is the same full-batch result up
    /// to rounding, with memory bounded by the chunk size (and much faster on
    /// systems where every multi-megabyte allocation costs page faults).
    ///
    /// # Panics
    ///
    /// If the shapes of `x` or `t` do not fit the network.
    pub fn loss_and_grad(&mut self, x: MatRef<'_>, t: MatRef<'_>, loss: Loss) -> f64 {
        let n = x.ncols();
        if n <= CHUNK {
            let y = self.forward(x);
            let value = loss.value(y.as_ref(), t);
            self.backward(loss.gradient(y.as_ref(), t).as_ref());
            return value;
        }
        let mut total = 0.0;
        let mut acc: Vec<Mat> = Vec::new();
        for start in (0..n).step_by(CHUNK) {
            let len = CHUNK.min(n - start);
            let w = len as f64 / n as f64;
            let (xc, tc) = (x.subcols(start, len), t.subcols(start, len));
            let y = self.forward(xc);
            total += w * loss.value(y.as_ref(), tc);
            self.backward(loss.gradient(y.as_ref(), tc).as_ref());
            let mut k = 0;
            for l in &self.layers {
                l.visit_params(&mut |_, g| {
                    if acc.len() == k {
                        acc.push(Mat::zeros(g.nrows(), g.ncols()));
                    }
                    let a = &mut acc[k];
                    for j in 0..g.ncols() {
                        for i in 0..g.nrows() {
                            a[(i, j)] += w * g[(i, j)];
                        }
                    }
                    k += 1;
                });
            }
        }
        let mut grads = acc.into_iter();
        for l in &mut self.layers {
            l.visit_grads_mut(&mut |g| {
                *g = grads.next().expect("one accumulator per parameter");
            });
        }
        total
    }

    /// Number of trainable parameters.
    pub fn num_params(&self) -> usize {
        self.layers.iter().map(Layer::num_params).sum()
    }

    /// All parameters as one vector: layer by layer, weights then biases, each
    /// matrix in column-major order.
    pub fn params(&self) -> Vec<f64> {
        self.flatten(false)
    }

    /// The gradients from the last backward pass, ordered as [`Sequential::params`].
    pub fn gradient(&self) -> Vec<f64> {
        self.flatten(true)
    }

    fn flatten(&self, grads: bool) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.num_params());
        for l in &self.layers {
            l.visit_params(&mut |p, g| {
                let m = if grads { g } else { p };
                for j in 0..m.ncols() {
                    out.extend((0..m.nrows()).map(|i| m[(i, j)]));
                }
            });
        }
        out
    }

    /// Overwrite all parameters from a vector ordered as [`Sequential::params`].
    ///
    /// # Panics
    ///
    /// If `w.len() != self.num_params()`.
    pub fn set_params(&mut self, w: &[f64]) {
        assert_eq!(w.len(), self.num_params(), "wrong number of parameters");
        let mut k = 0;
        for l in &mut self.layers {
            l.visit_params_mut(&mut |p, _| {
                for j in 0..p.ncols() {
                    for i in 0..p.nrows() {
                        p[(i, j)] = w[k];
                        k += 1;
                    }
                }
            });
        }
    }

    /// Apply one optimizer step using the stored gradients.
    pub fn step(&mut self, opt: &mut dyn Optimizer) {
        opt.begin_step();
        let mut index = 0;
        for l in &mut self.layers {
            l.visit_params_mut(&mut |p, g| {
                opt.update(index, p, g);
                index += 1;
            });
        }
    }

    /// One gradient step on a batch; returns the loss before the step.
    ///
    /// # Panics
    ///
    /// If the shapes of `x` or `t` do not fit the network.
    pub fn train_step(
        &mut self,
        x: MatRef<'_>,
        t: MatRef<'_>,
        loss: Loss,
        opt: &mut dyn Optimizer,
    ) -> f64 {
        let value = self.loss_and_grad(x, t, loss);
        self.step(opt);
        value
    }

    /// Train on `(x, t)` (samples as columns) with mini-batch gradient descent.
    /// `rng` shuffles the samples.
    pub fn fit(
        &mut self,
        x: MatRef<'_>,
        t: MatRef<'_>,
        opts: &FitOptions<'_>,
        opt: &mut dyn Optimizer,
        rng: &mut Rng,
    ) -> Result<History> {
        let n = x.ncols();
        if t.ncols() != n {
            return Err(Error::Dimension(format!(
                "{n} inputs but {} targets",
                t.ncols()
            )));
        }
        if x.nrows() != self.input_size() || t.nrows() != self.output_size() {
            return Err(Error::Dimension(format!(
                "data is {}→{} but the network is {}→{}",
                x.nrows(),
                t.nrows(),
                self.input_size(),
                self.output_size()
            )));
        }
        let batch = opts.batch_size.unwrap_or(n).clamp(1, n.max(1));
        let mut order: Vec<usize> = (0..n).collect();
        let mut history = History::default();
        let mut best: Option<(f64, usize, Vec<Layer>)> = None;
        for epoch in 0..opts.epochs {
            if opts.shuffle {
                rng.shuffle(&mut order);
            }
            let mut total = 0.0;
            for idx in order.chunks(batch) {
                let value = if idx.len() == n && !opts.shuffle {
                    self.train_step(x, t, opts.loss, opt)
                } else {
                    let (xb, tb) = (select_columns(x, idx), select_columns(t, idx));
                    self.train_step(xb.as_ref(), tb.as_ref(), opts.loss, opt)
                };
                total += value * idx.len() as f64;
            }
            history.train_loss.push(total / n as f64);
            if let Some((xv, tv)) = opts.validation {
                let v = self.loss(xv, tv, opts.loss);
                history.validation_loss.push(v);
                if let Some(patience) = opts.patience {
                    if best.as_ref().is_none_or(|b| v < b.0) {
                        best = Some((v, epoch, self.layers.clone()));
                    } else if epoch - best.as_ref().map_or(0, |b| b.1) >= patience {
                        break;
                    }
                }
            }
        }
        if let Some((_, epoch, layers)) = best {
            self.layers = layers;
            history.best_epoch = Some(epoch);
        }
        Ok(history)
    }
}

/// Result of [`gradient_check`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientCheck {
    /// `max |backprop − finite difference|` over all parameters.
    pub max_abs_error: f64,
    /// `max_abs_error / max |finite difference|`.
    pub max_rel_error: f64,
}

/// Compare backpropagation with central finite differences of step `h` for every
/// parameter. The network's parameters are restored afterwards.
///
/// # Panics
///
/// If the shapes of `x` or `t` do not fit the network.
pub fn gradient_check(
    net: &mut Sequential,
    x: MatRef<'_>,
    t: MatRef<'_>,
    loss: Loss,
    h: f64,
) -> GradientCheck {
    net.loss_and_grad(x, t, loss);
    let g = net.gradient();
    let w0 = net.params();
    let mut w = w0.clone();
    let (mut max_abs, mut scale) = (0.0f64, 0.0f64);
    for k in 0..w.len() {
        w[k] = w0[k] + h;
        net.set_params(&w);
        let fp = net.loss(x, t, loss);
        w[k] = w0[k] - h;
        net.set_params(&w);
        let fm = net.loss(x, t, loss);
        w[k] = w0[k];
        let fd = (fp - fm) / (2.0 * h);
        max_abs = max_abs.max((fd - g[k]).abs());
        scale = scale.max(fd.abs());
    }
    net.set_params(&w0);
    GradientCheck {
        max_abs_error: max_abs,
        max_rel_error: if scale > 0.0 {
            max_abs / scale
        } else {
            max_abs
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activation::Activation;
    use crate::data::one_hot;
    use crate::layer::{Conv2d, Dense, ImageShape, MaxPool2d};
    use crate::optim::{Adam, Sgd};
    use approx::assert_abs_diff_eq;

    fn random(rows: usize, cols: usize, rng: &mut Rng) -> Mat {
        Mat::from_fn(rows, cols, |_, _| rng.normal())
    }

    /// Random (non-zero) biases, so their gradients are tested in general position.
    fn jitter_biases(net: &mut Sequential, rng: &mut Rng) {
        for l in net.layers_mut() {
            match l {
                Layer::Dense(d) => d.bias = random(d.bias.nrows(), 1, rng),
                Layer::Conv2d(c) => c.bias = random(c.bias.nrows(), 1, rng),
                Layer::MaxPool2d(_) => {}
            }
        }
    }

    #[test]
    fn dense_layers_pass_gradient_check_for_every_activation_and_loss() {
        let mut rng = Rng::seed_from_u64(42);
        let hidden = [
            Activation::Linear,
            Activation::Logistic,
            Activation::Tanh,
            Activation::Relu,
            Activation::Radbas,
        ];
        let x = random(4, 7, &mut rng);
        for &f in &hidden {
            // Regression head (MSE).
            let mut net = Sequential::new()
                .with(Dense::new(4, 5, f, &mut rng))
                .with(Dense::new(5, 3, Activation::Linear, &mut rng));
            jitter_biases(&mut net, &mut rng);
            let t = random(3, 7, &mut rng);
            let c = gradient_check(&mut net, x.as_ref(), t.as_ref(), Loss::Mse, 1e-6);
            assert!(c.max_rel_error < 1e-7, "{f:?} + MSE: {c:?}");
            // Classification head (softmax + cross-entropy).
            let mut net = Sequential::new()
                .with(Dense::new(4, 6, f, &mut rng))
                .with(Dense::new(6, 3, Activation::Softmax, &mut rng));
            jitter_biases(&mut net, &mut rng);
            let t = one_hot(&[0, 1, 2, 2, 1, 0, 1], 3);
            let c = gradient_check(&mut net, x.as_ref(), t.as_ref(), Loss::CrossEntropy, 1e-6);
            assert!(c.max_rel_error < 1e-7, "{f:?} + CE: {c:?}");
        }
    }

    #[test]
    fn conv_and_pool_layers_pass_gradient_check() {
        let mut rng = Rng::seed_from_u64(3);
        let shape = ImageShape::new(2, 7, 6);
        for act in [Activation::Linear, Activation::Tanh, Activation::Relu] {
            let conv = Conv2d::new(shape, 3, 3, act, &mut rng);
            let pool = MaxPool2d::new(conv.output_shape(), 2);
            let flat = pool.output_shape().len();
            let mut net = Sequential::new().with(conv).with(pool).with(Dense::new(
                flat,
                4,
                Activation::Softmax,
                &mut rng,
            ));
            jitter_biases(&mut net, &mut rng);
            let x = random(shape.len(), 3, &mut rng);
            let t = one_hot(&[1, 3, 0], 4);
            let c = gradient_check(&mut net, x.as_ref(), t.as_ref(), Loss::CrossEntropy, 1e-6);
            assert!(c.max_rel_error < 1e-6, "{act:?}: {c:?}");
        }
    }

    #[test]
    fn input_gradient_matches_finite_differences() {
        let mut rng = Rng::seed_from_u64(9);
        let shape = ImageShape::new(1, 6, 6);
        let mut net = Sequential::new()
            .with(Conv2d::new(shape, 2, 3, Activation::Tanh, &mut rng))
            .with(MaxPool2d::new(ImageShape::new(2, 4, 4), 2))
            .with(Dense::new(8, 2, Activation::Linear, &mut rng));
        let x = random(36, 2, &mut rng);
        let t = random(2, 2, &mut rng);
        let y = net.forward(x.as_ref());
        let gx = net.backward(Loss::Mse.gradient(y.as_ref(), t.as_ref()).as_ref());
        let h = 1e-6;
        for k in [0, 7, 14, 21, 35] {
            for n in 0..2 {
                let (mut xp, mut xm) = (x.clone(), x.clone());
                xp[(k, n)] += h;
                xm[(k, n)] -= h;
                let fd = (net.loss(xp.as_ref(), t.as_ref(), Loss::Mse)
                    - net.loss(xm.as_ref(), t.as_ref(), Loss::Mse))
                    / (2.0 * h);
                assert_abs_diff_eq!(gx[(k, n)], fd, epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn conv_matches_direct_cross_correlation() {
        let mut rng = Rng::seed_from_u64(5);
        let shape = ImageShape::new(2, 5, 4);
        let conv = Conv2d::new(shape, 2, 2, Activation::Linear, &mut rng);
        let x = random(shape.len(), 1, &mut rng);
        let net = Sequential::new().with(conv.clone());
        let y = net.predict(x.as_ref());
        let out = conv.output_shape();
        for f in 0..2 {
            for i in 0..out.height {
                for j in 0..out.width {
                    let mut s = conv.bias[(f, 0)];
                    for c in 0..2 {
                        let k = conv.kernel_matrix(f, c);
                        for p in 0..2 {
                            for q in 0..2 {
                                s += k[(p, q)] * x[(shape.index(c, i + p, j + q), 0)];
                            }
                        }
                    }
                    assert_abs_diff_eq!(y[(out.index(f, i, j), 0)], s, epsilon = 1e-14);
                }
            }
        }
    }

    #[test]
    fn params_round_trip_and_step_uses_gradients() {
        let mut rng = Rng::seed_from_u64(1);
        let mut net = Sequential::new()
            .with(Dense::new(3, 4, Activation::Tanh, &mut rng))
            .with(Dense::new(4, 2, Activation::Linear, &mut rng));
        assert_eq!(net.num_params(), 4 * 4 + 2 * 5);
        let w = net.params();
        let x = random(3, 5, &mut rng);
        let t = random(2, 5, &mut rng);
        net.loss_and_grad(x.as_ref(), t.as_ref(), Loss::Mse);
        let g = net.gradient();
        net.step(&mut Sgd::new(0.1));
        for ((a, b), gk) in net.params().iter().zip(&w).zip(&g) {
            assert_abs_diff_eq!(*a, b - 0.1 * gk, epsilon = 1e-15);
        }
        net.set_params(&w);
        assert_eq!(net.params(), w);
    }

    #[test]
    fn fit_reduces_loss_with_every_optimizer() {
        // y = sin(x) on [−3, 3].
        let x = Mat::from_fn(1, 64, |_, j| -3.0 + 6.0 * j as f64 / 63.0);
        let t = Mat::from_fn(1, 64, |_, j| x[(0, j)].sin());
        let opts = FitOptions {
            loss: Loss::Mse,
            epochs: 300,
            batch_size: Some(16),
            ..FitOptions::default()
        };
        let optimizers: Vec<Box<dyn Optimizer>> = vec![
            Box::new(Sgd::new(0.1)),
            Box::new(Sgd::with_momentum(0.05, 0.9)),
            Box::new(Adam::new(0.01)),
        ];
        for mut opt in optimizers {
            let mut rng = Rng::seed_from_u64(11);
            let mut net = Sequential::new()
                .with(Dense::new(1, 10, Activation::Tanh, &mut rng))
                .with(Dense::new(10, 1, Activation::Linear, &mut rng));
            let h = net
                .fit(x.as_ref(), t.as_ref(), &opts, opt.as_mut(), &mut rng)
                .unwrap();
            let (first, last) = (h.train_loss[0], *h.train_loss.last().unwrap());
            assert!(last < 0.02 && last < first / 5.0, "{first} → {last}");
        }
    }

    #[test]
    fn early_stopping_restores_best_weights() {
        let mut rng = Rng::seed_from_u64(2);
        let x = random(2, 20, &mut rng);
        let t = random(1, 20, &mut rng);
        let (xv, tv) = (random(2, 10, &mut rng), random(1, 10, &mut rng));
        let mut net = Sequential::new()
            .with(Dense::new(2, 20, Activation::Tanh, &mut rng))
            .with(Dense::new(20, 1, Activation::Linear, &mut rng));
        let opts = FitOptions {
            epochs: 2000,
            batch_size: None,
            validation: Some((xv.as_ref(), tv.as_ref())),
            patience: Some(5),
            ..FitOptions::default()
        };
        let h = net
            .fit(x.as_ref(), t.as_ref(), &opts, &mut Sgd::new(0.2), &mut rng)
            .unwrap();
        let best = h.best_epoch.unwrap();
        let min = h
            .validation_loss
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert_abs_diff_eq!(h.validation_loss[best], min);
        assert_abs_diff_eq!(
            net.loss(xv.as_ref(), tv.as_ref(), Loss::Mse),
            min,
            epsilon = 1e-12
        );
    }

    #[test]
    fn chunked_gradient_equals_full_batch() {
        let mut rng = Rng::seed_from_u64(4);
        let mut net = Sequential::new()
            .with(Dense::new(2, 5, Activation::Tanh, &mut rng))
            .with(Dense::new(5, 3, Activation::Softmax, &mut rng));
        let n = CHUNK + 1000;
        let x = random(2, n, &mut rng);
        let labels: Vec<usize> = (0..n).map(|j| j % 3).collect();
        let t = one_hot(&labels, 3);
        let chunked = net.loss_and_grad(x.as_ref(), t.as_ref(), Loss::CrossEntropy);
        let g_chunked = net.gradient();
        // The same batch in one piece, through the layers directly.
        let y = net.forward(x.as_ref());
        let full = Loss::CrossEntropy.value(y.as_ref(), t.as_ref());
        net.backward(Loss::CrossEntropy.gradient(y.as_ref(), t.as_ref()).as_ref());
        assert_abs_diff_eq!(chunked, full, epsilon = 1e-13);
        for (a, b) in g_chunked.iter().zip(net.gradient()) {
            assert_abs_diff_eq!(*a, b, epsilon = 1e-13);
        }
    }

    #[test]
    fn fit_rejects_mismatched_data() {
        let mut rng = Rng::seed_from_u64(0);
        let mut net = Sequential::new().with(Dense::new(2, 1, Activation::Linear, &mut rng));
        let x = Mat::zeros(3, 4);
        let t = Mat::zeros(1, 4);
        assert!(
            net.fit(
                x.as_ref(),
                t.as_ref(),
                &FitOptions::default(),
                &mut Sgd::new(0.1),
                &mut rng
            )
            .is_err()
        );
    }
}
