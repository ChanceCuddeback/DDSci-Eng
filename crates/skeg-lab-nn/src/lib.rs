//! A small neural-network library for Brunton & Kutz, Ch. 6 (1st edition), built on
//! faer alone.
//!
//! | Module | Book section | Contents |
//! |---|---|---|
//! | [`activation`] | 6.2 | [`Activation`]: linear, step, logistic, tanh, `ReLU` (Eq. 6.11), radial basis, softmax |
//! | [`loss`] | 6.3–6.4 | [`Loss`]: mean squared error (Eq. 6.25), categorical cross-entropy |
//! | [`layer`] | 6.2, 6.5 | [`Dense`], [`Conv2d`] (`valid`, stride 1), [`MaxPool2d`] |
//! | [`network`] | 6.3–6.4 | [`Sequential`]: forward pass, backpropagation, mini-batch training, [`gradient_check`] |
//! | [`optim`] | 6.4 | [`Sgd`] (with optional momentum) and [`Adam`], with Keras' update rules |
//! | [`data`] | 6.1–6.6 | one-hot targets, accuracy, confusion matrices, MATLAB's `mapminmax` |
//! | [`rng`] | | seeded `SplitMix64` for initialization and shuffling |
//!
//! Data are **samples as columns**: inputs `n × N`, outputs `m × N`, as `X` and `Y`
//! in Eq. 6.8. Images are flattened channel by channel in column-major order
//! ([`ImageShape::index`]).
//!
//! ```
//! use skeg_lab_nn::{Activation, Dense, FitOptions, Loss, Rng, Sequential, Sgd};
//! use skeg_lab_core::Mat;
//!
//! // Learn XOR with a 2-4-1 network.
//! let x = Mat::from_fn(2, 4, |i, j| f64::from(((j >> i) & 1) as u8));
//! let t = Mat::from_fn(1, 4, |_, j| f64::from(((j & 1) ^ (j >> 1)) as u8));
//! let mut rng = Rng::seed_from_u64(0);
//! let mut net = Sequential::new()
//!     .with(Dense::new(2, 4, Activation::Tanh, &mut rng))
//!     .with(Dense::new(4, 1, Activation::Logistic, &mut rng));
//! let opts = FitOptions { loss: Loss::Mse, epochs: 3000, batch_size: None, ..FitOptions::default() };
//! net.fit(x.as_ref(), t.as_ref(), &opts, &mut Sgd::with_momentum(0.5, 0.9), &mut rng)?;
//! let y = net.predict(x.as_ref());
//! assert!((0..4).all(|j| (y[(0, j)] - t[(0, j)]).abs() < 0.2));
//! # Ok::<(), skeg_lab_core::Error>(())
//! ```
//!
//! Not included: dropout, batch normalization, padding or strides other than the
//! defaults above, recurrent layers, and GPU execution. For larger models use a
//! deep-learning framework; the 2nd-edition RL examples (`ch11-rl`) use `burn`.

pub mod activation;
pub mod data;
pub mod layer;
pub mod loss;
pub mod network;
pub mod optim;
pub mod rng;

pub use activation::Activation;
pub use data::{MinMaxScaler, accuracy, argmax_columns, confusion_matrix, one_hot, select_columns};
pub use layer::{Conv2d, Dense, ImageShape, Layer, MaxPool2d};
pub use loss::Loss;
pub use network::{CHUNK, FitOptions, GradientCheck, History, Sequential, gradient_check};
pub use optim::{Adam, Optimizer, Sgd};
pub use rng::Rng;
