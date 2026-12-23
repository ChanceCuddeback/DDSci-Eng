//! Layers: fully connected ([`Dense`]), 2-D convolution ([`Conv2d`]) and max pooling
//! ([`MaxPool2d`]), gathered in the [`Layer`] enum that a
//! [`Sequential`](crate::Sequential) network stacks.
//!
//! Data flow through every layer as `features × samples` matrices (one sample per
//! column, as `X` in Eq. 6.8). Images are flattened into a column channel by channel,
//! each channel in column-major (MATLAB) order: pixel `(c, i, j)` of a `C × H × W`
//! image is entry `c·H·W + i + j·H`. See [`ImageShape::index`].

use skeg_lab_core::faer::linalg::matmul::matmul;
use skeg_lab_core::faer::{Accum, Par};
use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::activation::Activation;
use crate::rng::Rng;

/// Glorot (Xavier) uniform initialization, Keras' default: entries uniform on
/// `±√(6 / (fan_in + fan_out))`.
fn glorot(rows: usize, cols: usize, fan_in: usize, fan_out: usize, rng: &mut Rng) -> Mat {
    let limit = (6.0 / (fan_in + fan_out) as f64).sqrt();
    Mat::from_fn(rows, cols, |_, _| rng.uniform_range(-limit, limit))
}

/// `A B`, single-threaded. faer's default (Rayon) parallel product is 20–100× slower
/// for the shapes of mini-batch training, such as `16 × 73 728` times
/// `73 728 × 25` in a convolution's weight gradient.
fn mul(a: MatRef<'_>, b: MatRef<'_>) -> Mat {
    let mut c = Mat::zeros(a.nrows(), b.ncols());
    matmul(c.as_mut(), Accum::Replace, a, b, 1.0, Par::Seq);
    c
}

/// Add the column vector `b` to every column of `z`.
fn add_bias(z: &mut Mat, b: &Mat) {
    for j in 0..z.ncols() {
        for i in 0..z.nrows() {
            z[(i, j)] += b[(i, 0)];
        }
    }
}

/// Row sums of `g` as a column (the bias gradient).
fn row_sums(g: &Mat) -> Mat {
    Mat::from_fn(g.nrows(), 1, |i, _| (0..g.ncols()).map(|j| g[(i, j)]).sum())
}

/// Values cached by a forward pass for the backward pass.
#[derive(Clone, Debug)]
struct Cache {
    /// Layer input (or its `im2col` expansion for a convolution).
    input: Mat,
    /// Pre-activation `Z`.
    z: Mat,
    /// Output `A = f(Z)`.
    a: Mat,
}

/// A fully connected layer `A = f(W X + b 1ᵀ)` (Eq. 6.10).
#[derive(Clone, Debug)]
pub struct Dense {
    /// `outputs × inputs` weights (the book's `A_j`).
    pub weights: Mat,
    /// `outputs × 1` biases.
    pub bias: Mat,
    /// Activation applied after the affine map.
    pub activation: Activation,
    grad_w: Mat,
    grad_b: Mat,
    cache: Option<Cache>,
}

impl Dense {
    /// Glorot-uniform weights and zero biases (Keras' defaults).
    pub fn new(inputs: usize, outputs: usize, activation: Activation, rng: &mut Rng) -> Self {
        let w = glorot(outputs, inputs, inputs, outputs, rng);
        Self::from_parts(w, Mat::zeros(outputs, 1), activation)
    }

    /// A layer with given weights (`outputs × inputs`) and biases (`outputs × 1`).
    pub fn from_weights(weights: Mat, bias: Mat, activation: Activation) -> Result<Self> {
        if bias.nrows() != weights.nrows() || bias.ncols() != 1 {
            return Err(Error::Dimension(format!(
                "bias is {}×{}, expected {}×1",
                bias.nrows(),
                bias.ncols(),
                weights.nrows()
            )));
        }
        Ok(Self::from_parts(weights, bias, activation))
    }

    fn from_parts(weights: Mat, bias: Mat, activation: Activation) -> Self {
        let (r, c) = (weights.nrows(), weights.ncols());
        Self {
            weights,
            bias,
            activation,
            grad_w: Mat::zeros(r, c),
            grad_b: Mat::zeros(r, 1),
            cache: None,
        }
    }

    /// `∂L/∂W` from the last backward pass.
    pub fn grad_weights(&self) -> MatRef<'_> {
        self.grad_w.as_ref()
    }

    /// `∂L/∂b` from the last backward pass.
    pub fn grad_bias(&self) -> MatRef<'_> {
        self.grad_b.as_ref()
    }

    fn pre_activation(&self, x: MatRef<'_>) -> Mat {
        assert_eq!(
            x.nrows(),
            self.weights.ncols(),
            "dense layer expects {} inputs",
            self.weights.ncols()
        );
        let mut z = mul(self.weights.as_ref(), x);
        add_bias(&mut z, &self.bias);
        z
    }

    fn forward(&mut self, x: MatRef<'_>) -> Mat {
        let z = self.pre_activation(x);
        let a = self.activation.apply(z.as_ref());
        self.cache = Some(Cache {
            input: x.to_owned(),
            z,
            a: a.clone(),
        });
        a
    }

    fn backward(&mut self, grad: MatRef<'_>) -> Mat {
        let c = self.cache.as_ref().expect("backward() before forward()");
        let gz = self.activation.backward(c.z.as_ref(), c.a.as_ref(), grad);
        self.grad_w = mul(gz.as_ref(), c.input.transpose());
        self.grad_b = row_sums(&gz);
        mul(self.weights.transpose(), gz.as_ref())
    }
}

/// Size of an image volume: `channels × height × width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageShape {
    /// Number of channels (1 for grayscale; the number of filters after a [`Conv2d`]).
    pub channels: usize,
    /// Rows.
    pub height: usize,
    /// Columns.
    pub width: usize,
}

impl ImageShape {
    /// A `channels × height × width` volume.
    pub fn new(channels: usize, height: usize, width: usize) -> Self {
        Self {
            channels,
            height,
            width,
        }
    }

    /// Entries in one flattened image.
    pub fn len(&self) -> usize {
        self.channels * self.height * self.width
    }

    /// Whether the volume is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Position of pixel `(c, i, j)` in a flattened column: `c·H·W + i + j·H`.
    pub fn index(&self, c: usize, i: usize, j: usize) -> usize {
        c * self.height * self.width + i + j * self.height
    }
}

/// A 2-D convolution layer with `valid` padding and stride 1, followed by an
/// element-wise activation: MATLAB's `convolution2dLayer` (with a `reluLayer`) or
/// Keras' `Conv2D`.
///
/// As in every deep-learning library the "convolution" is a cross-correlation:
/// `z[f, i, j] = b_f + Σ_{c,p,q} w[f, c, p, q] · x[c, i + p, j + q]`. The output is
/// `filters × (H − k + 1) × (W − k + 1)`. Weights are stored as a
/// `filters × (C·k·k)` matrix whose column `c·k·k + p + q·k` holds `w[·, c, p, q]`,
/// so the forward pass is one matrix product with the `im2col` expansion of the input.
#[derive(Clone, Debug)]
pub struct Conv2d {
    /// Input volume.
    pub input: ImageShape,
    /// Kernel size `k` (square kernels).
    pub kernel: usize,
    /// `filters × (C·k·k)` weights.
    pub weights: Mat,
    /// `filters × 1` biases.
    pub bias: Mat,
    /// Activation applied element-wise to the feature maps.
    pub activation: Activation,
    grad_w: Mat,
    grad_b: Mat,
    cache: Option<Cache>,
}

impl Conv2d {
    /// `filters` kernels of size `kernel × kernel` with Glorot-uniform weights
    /// (Keras' fan-in `C·k²` and fan-out `F·k²`) and zero biases.
    ///
    /// # Panics
    ///
    /// If the kernel is larger than the image, or `activation` is softmax.
    pub fn new(
        input: ImageShape,
        filters: usize,
        kernel: usize,
        activation: Activation,
        rng: &mut Rng,
    ) -> Self {
        let k2 = kernel * kernel;
        let w = glorot(
            filters,
            input.channels * k2,
            input.channels * k2,
            filters * k2,
            rng,
        );
        Self::from_weights(input, kernel, w, Mat::zeros(filters, 1), activation)
            .expect("shapes are consistent by construction")
    }

    /// A layer with given weights (`filters × (C·k·k)`, see the type docs for the
    /// column order) and biases (`filters × 1`).
    ///
    /// # Panics
    ///
    /// If `activation` is softmax (it is not element-wise).
    pub fn from_weights(
        input: ImageShape,
        kernel: usize,
        weights: Mat,
        bias: Mat,
        activation: Activation,
    ) -> Result<Self> {
        assert!(
            activation != Activation::Softmax,
            "softmax is not an element-wise activation"
        );
        if kernel == 0 || kernel > input.height || kernel > input.width {
            return Err(Error::InvalidArgument(format!(
                "kernel {kernel} does not fit a {}×{} image",
                input.height, input.width
            )));
        }
        if weights.ncols() != input.channels * kernel * kernel
            || bias.nrows() != weights.nrows()
            || bias.ncols() != 1
        {
            return Err(Error::Dimension(format!(
                "weights {}×{} and bias {}×{} do not fit {} channels and kernel {kernel}",
                weights.nrows(),
                weights.ncols(),
                bias.nrows(),
                bias.ncols(),
                input.channels
            )));
        }
        let (r, c) = (weights.nrows(), weights.ncols());
        Ok(Self {
            input,
            kernel,
            weights,
            bias,
            activation,
            grad_w: Mat::zeros(r, c),
            grad_b: Mat::zeros(r, 1),
            cache: None,
        })
    }

    /// Number of filters.
    pub fn filters(&self) -> usize {
        self.weights.nrows()
    }

    /// Output volume `filters × (H − k + 1) × (W − k + 1)`.
    pub fn output_shape(&self) -> ImageShape {
        ImageShape::new(
            self.filters(),
            self.input.height - self.kernel + 1,
            self.input.width - self.kernel + 1,
        )
    }

    /// Kernel `f` of channel `c` as a `k × k` matrix.
    pub fn kernel_matrix(&self, f: usize, c: usize) -> Mat {
        let k = self.kernel;
        Mat::from_fn(k, k, |p, q| self.weights[(f, c * k * k + p + q * k)])
    }

    /// `∂L/∂W` from the last backward pass.
    pub fn grad_weights(&self) -> MatRef<'_> {
        self.grad_w.as_ref()
    }

    /// `∂L/∂b` from the last backward pass.
    pub fn grad_bias(&self) -> MatRef<'_> {
        self.grad_b.as_ref()
    }

    /// `(C·k·k) × (N·Ho·Wo)` patch matrix: column `n·Ho·Wo + i + j·Ho` is the patch
    /// of sample `n` whose top-left corner is `(i, j)`.
    fn im2col(&self, x: MatRef<'_>) -> Mat {
        let s = self.input;
        assert_eq!(x.nrows(), s.len(), "conv layer expects {} inputs", s.len());
        let x = x.to_owned(); // contiguous columns
        let k = self.kernel;
        let out = self.output_shape();
        let (ho, wo) = (out.height, out.width);
        let per = ho * wo;
        let mut cols = Mat::zeros(s.channels * k * k, x.ncols() * per);
        for n in 0..x.ncols() {
            let xn = x.col_as_slice(n);
            for j in 0..wo {
                for i in 0..ho {
                    let patch = cols.col_as_slice_mut(n * per + i + j * ho);
                    for c in 0..s.channels {
                        for q in 0..k {
                            let src = s.index(c, i, j + q);
                            let dst = c * k * k + q * k;
                            patch[dst..dst + k].copy_from_slice(&xn[src..src + k]);
                        }
                    }
                }
            }
        }
        cols
    }

    /// `filters × (N·Ho·Wo)` (one row per filter) to `(F·Ho·Wo) × N` (one column
    /// per sample), and back.
    fn to_columns(y: &Mat, per: usize, n: usize) -> Mat {
        let f = y.nrows();
        let mut z = Mat::zeros(f * per, n);
        for s in 0..n {
            let zs = z.col_as_slice_mut(s);
            for pos in 0..per {
                let yc = y.col_as_slice(s * per + pos);
                for (r, &v) in yc.iter().enumerate() {
                    zs[r * per + pos] = v;
                }
            }
        }
        z
    }

    fn from_columns(g: &Mat, filters: usize, per: usize) -> Mat {
        let n = g.ncols();
        let mut y = Mat::zeros(filters, n * per);
        for s in 0..n {
            let gs = g.col_as_slice(s);
            for pos in 0..per {
                let yc = y.col_as_slice_mut(s * per + pos);
                for (r, v) in yc.iter_mut().enumerate() {
                    *v = gs[r * per + pos];
                }
            }
        }
        y
    }

    fn pre_activation(&self, x: MatRef<'_>) -> (Mat, Mat) {
        let cols = self.im2col(x);
        let mut y = mul(self.weights.as_ref(), cols.as_ref());
        add_bias(&mut y, &self.bias);
        let out = self.output_shape();
        let z = Self::to_columns(&y, out.height * out.width, x.ncols());
        (cols, z)
    }

    fn forward(&mut self, x: MatRef<'_>) -> Mat {
        let (cols, z) = self.pre_activation(x);
        let a = self.activation.apply(z.as_ref());
        self.cache = Some(Cache {
            input: cols,
            z,
            a: a.clone(),
        });
        a
    }

    fn backward(&mut self, grad: MatRef<'_>) -> Mat {
        let c = self.cache.as_ref().expect("backward() before forward()");
        let gz = self.activation.backward(c.z.as_ref(), c.a.as_ref(), grad);
        let out = self.output_shape();
        let per = out.height * out.width;
        let gy = Self::from_columns(&gz, self.filters(), per);
        self.grad_w = mul(gy.as_ref(), c.input.transpose());
        self.grad_b = row_sums(&gy);
        // col2im: scatter-add the patch gradients back onto the input pixels.
        let gcols = mul(self.weights.transpose(), gy.as_ref());
        let s = self.input;
        let k = self.kernel;
        let n_samples = grad.ncols();
        let mut gx = Mat::zeros(s.len(), n_samples);
        for n in 0..n_samples {
            let gxn = gx.col_as_slice_mut(n);
            for j in 0..out.width {
                for i in 0..out.height {
                    let patch = gcols.col_as_slice(n * per + i + j * out.height);
                    for ch in 0..s.channels {
                        for q in 0..k {
                            let dst = s.index(ch, i, j + q);
                            let src = ch * k * k + q * k;
                            for (d, v) in gxn[dst..dst + k].iter_mut().zip(&patch[src..src + k]) {
                                *d += v;
                            }
                        }
                    }
                }
            }
        }
        gx
    }
}

/// Max pooling over non-overlapping `size × size` windows (stride = `size`), each
/// channel separately: MATLAB's `maxPooling2dLayer(size, 'Stride', size)`, Keras'
/// `MaxPool2D(size, strides=size)`. Trailing rows or columns that do not fill a
/// window are dropped (`valid` padding). Ties go to the first maximum in
/// column-major window order.
#[derive(Clone, Debug)]
pub struct MaxPool2d {
    /// Input volume.
    pub input: ImageShape,
    /// Window size and stride.
    pub size: usize,
    /// For each output entry and sample, the input row holding the maximum.
    argmax: Vec<usize>,
    batch: usize,
}

impl MaxPool2d {
    /// Pool `input` over `size × size` windows.
    ///
    /// # Panics
    ///
    /// If `size` is zero or larger than the image.
    pub fn new(input: ImageShape, size: usize) -> Self {
        assert!(
            size > 0 && size <= input.height && size <= input.width,
            "pool size {size} does not fit a {}×{} image",
            input.height,
            input.width
        );
        Self {
            input,
            size,
            argmax: Vec::new(),
            batch: 0,
        }
    }

    /// Output volume `C × ⌊H / size⌋ × ⌊W / size⌋`.
    pub fn output_shape(&self) -> ImageShape {
        ImageShape::new(
            self.input.channels,
            self.input.height / self.size,
            self.input.width / self.size,
        )
    }

    /// Pool and record where each maximum came from.
    fn pool(&self, x: MatRef<'_>) -> (Mat, Vec<usize>) {
        let s = self.input;
        assert_eq!(x.nrows(), s.len(), "pool layer expects {} inputs", s.len());
        let out = self.output_shape();
        let mut y = Mat::zeros(out.len(), x.ncols());
        let mut arg = vec![0; out.len() * x.ncols()];
        for n in 0..x.ncols() {
            for c in 0..s.channels {
                for j in 0..out.width {
                    for i in 0..out.height {
                        let mut best = (f64::NEG_INFINITY, 0);
                        for q in 0..self.size {
                            for p in 0..self.size {
                                let r = s.index(c, i * self.size + p, j * self.size + q);
                                if x[(r, n)] > best.0 {
                                    best = (x[(r, n)], r);
                                }
                            }
                        }
                        let o = out.index(c, i, j);
                        y[(o, n)] = best.0;
                        arg[n * out.len() + o] = best.1;
                    }
                }
            }
        }
        (y, arg)
    }

    fn forward(&mut self, x: MatRef<'_>) -> Mat {
        let (y, arg) = self.pool(x);
        self.argmax = arg;
        self.batch = x.ncols();
        y
    }

    fn backward(&mut self, grad: MatRef<'_>) -> Mat {
        assert_eq!(grad.ncols(), self.batch, "backward() before forward()");
        let m = self.output_shape().len();
        let mut gx = Mat::zeros(self.input.len(), self.batch);
        for n in 0..self.batch {
            for o in 0..m {
                gx[(self.argmax[n * m + o], n)] += grad[(o, n)];
            }
        }
        gx
    }
}

/// One layer of a [`Sequential`](crate::Sequential) network.
#[derive(Clone, Debug)]
pub enum Layer {
    /// Fully connected.
    Dense(Dense),
    /// 2-D convolution.
    Conv2d(Conv2d),
    /// Max pooling.
    MaxPool2d(MaxPool2d),
}

impl From<Dense> for Layer {
    fn from(l: Dense) -> Self {
        Self::Dense(l)
    }
}

impl From<Conv2d> for Layer {
    fn from(l: Conv2d) -> Self {
        Self::Conv2d(l)
    }
}

impl From<MaxPool2d> for Layer {
    fn from(l: MaxPool2d) -> Self {
        Self::MaxPool2d(l)
    }
}

impl Layer {
    /// Inputs per sample.
    pub fn input_size(&self) -> usize {
        match self {
            Self::Dense(l) => l.weights.ncols(),
            Self::Conv2d(l) => l.input.len(),
            Self::MaxPool2d(l) => l.input.len(),
        }
    }

    /// Outputs per sample.
    pub fn output_size(&self) -> usize {
        match self {
            Self::Dense(l) => l.weights.nrows(),
            Self::Conv2d(l) => l.output_shape().len(),
            Self::MaxPool2d(l) => l.output_shape().len(),
        }
    }

    /// Output for a batch `x` (`inputs × samples`), without caching anything.
    ///
    /// # Panics
    ///
    /// If `x` has the wrong number of rows.
    pub fn infer(&self, x: MatRef<'_>) -> Mat {
        match self {
            Self::Dense(l) => l.activation.apply(l.pre_activation(x).as_ref()),
            Self::Conv2d(l) => l.activation.apply(l.pre_activation(x).1.as_ref()),
            Self::MaxPool2d(l) => l.pool(x).0,
        }
    }

    /// Output for a batch, caching what [`Layer::backward`] needs.
    ///
    /// # Panics
    ///
    /// If `x` has the wrong number of rows.
    pub fn forward(&mut self, x: MatRef<'_>) -> Mat {
        match self {
            Self::Dense(l) => l.forward(x),
            Self::Conv2d(l) => l.forward(x),
            Self::MaxPool2d(l) => l.forward(x),
        }
    }

    /// Given `∂L/∂(output)` for the batch of the last [`Layer::forward`], store the
    /// parameter gradients and return `∂L/∂(input)`.
    ///
    /// # Panics
    ///
    /// If called before `forward`, or with a batch of another size.
    pub fn backward(&mut self, grad: MatRef<'_>) -> Mat {
        match self {
            Self::Dense(l) => l.backward(grad),
            Self::Conv2d(l) => l.backward(grad),
            Self::MaxPool2d(l) => l.backward(grad),
        }
    }

    /// Number of trainable parameters.
    pub fn num_params(&self) -> usize {
        match self {
            Self::Dense(l) => l.weights.nrows() * (l.weights.ncols() + 1),
            Self::Conv2d(l) => l.weights.nrows() * (l.weights.ncols() + 1),
            Self::MaxPool2d(_) => 0,
        }
    }

    /// Visit each parameter matrix with its gradient, weights before biases.
    pub fn visit_params_mut(&mut self, f: &mut dyn FnMut(&mut Mat, &Mat)) {
        match self {
            Self::Dense(l) => {
                f(&mut l.weights, &l.grad_w);
                f(&mut l.bias, &l.grad_b);
            }
            Self::Conv2d(l) => {
                f(&mut l.weights, &l.grad_w);
                f(&mut l.bias, &l.grad_b);
            }
            Self::MaxPool2d(_) => {}
        }
    }

    /// Visit each parameter's gradient, mutably, in the order of
    /// [`Layer::visit_params_mut`].
    pub(crate) fn visit_grads_mut(&mut self, f: &mut dyn FnMut(&mut Mat)) {
        match self {
            Self::Dense(l) => {
                f(&mut l.grad_w);
                f(&mut l.grad_b);
            }
            Self::Conv2d(l) => {
                f(&mut l.grad_w);
                f(&mut l.grad_b);
            }
            Self::MaxPool2d(_) => {}
        }
    }

    /// Visit each parameter matrix with its gradient (read only), in the order of
    /// [`Layer::visit_params_mut`].
    pub fn visit_params(&self, f: &mut dyn FnMut(&Mat, &Mat)) {
        match self {
            Self::Dense(l) => {
                f(&l.weights, &l.grad_w);
                f(&l.bias, &l.grad_b);
            }
            Self::Conv2d(l) => {
                f(&l.weights, &l.grad_w);
                f(&l.bias, &l.grad_b);
            }
            Self::MaxPool2d(_) => {}
        }
    }
}
