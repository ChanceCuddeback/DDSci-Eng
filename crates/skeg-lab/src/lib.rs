//! Umbrella crate for the `skeg-lab` toolkit: depend on this one crate and pick
//! modules with Cargo features (all on by default).
//!
//! | Module | Crate | Book chapter |
//! |---|---|---|
//! | [`core`] | `skeg-lab-core` | shared types, grids, image I/O |
//! | `decomp` | `skeg-lab-decomp` | 1: SVD, PCA, randomized SVD |
//! | `spectral` | `skeg-lab-spectral` | 2: Fourier series, FFT, spectral PDEs, spectrograms, wavelets |
//! | `sparse` | `skeg-lab-sparse` | 3: compressed sensing, LASSO, robust PCA, sensor placement |
//! | `regression` | `skeg-lab-regression` | 4: curve fitting, optimizers, ridge/Huber, cross-validation, AIC/BIC |
//! | `classify` | `skeg-lab-classify` | 5: k-means, dendrograms, GMM/EM, LDA/QDA, SVM, trees and random forests |
//! | `dynamics` | `skeg-lab-dynamics` | ODEs, benchmark systems |
//! | `control` | `skeg-lab-control` | 8: state space, LQR, Kalman, Riccati, Lyapunov, lsim |
//! | `sysid` | `skeg-lab-sysid` | 7, 9: DMD, `SINDy`, EDMD, HAVOK, ERA/OKID |
//! | `nn` | `skeg-lab-nn` | 6: dense/conv/pool layers, backpropagation, SGD/momentum/Adam |
//! | `mlc` | `skeg-lab-mlc` | 10: genetic algorithms, extremum-seeking control |
//! | `rom` | `skeg-lab-rom` | 11: POD, Galerkin reduced-order models, symmetry alignment |
//! | `interp` | `skeg-lab-interp` | 12: gappy POD, sensor selection, DEIM / Q-DEIM |
//! | `plot` | `skeg-lab-plot` | figures |
//! | `chip` | [`skeg`](https://github.com/ChanceCuddeback/DDSci-Eng/tree/main/crates/skeg) | hands designs over to code for small chips |
//!
//! In another project:
//! ```toml
//! [dependencies]
//! skeg-lab = { path = "../DDSci-Eng/crates/skeg-lab", default-features = false, features = ["decomp", "plot"] }
//! ```

#[cfg(feature = "chip")]
pub mod chip;

pub use skeg_lab_core as core;
pub use skeg_lab_core::{Error, Mat, MatRef, Result, faer};

#[cfg(feature = "classify")]
pub use skeg_lab_classify as classify;
#[cfg(feature = "control")]
pub use skeg_lab_control as control;
#[cfg(feature = "decomp")]
pub use skeg_lab_decomp as decomp;
#[cfg(feature = "dynamics")]
pub use skeg_lab_dynamics as dynamics;
#[cfg(feature = "interp")]
pub use skeg_lab_interp as interp;
#[cfg(feature = "mlc")]
pub use skeg_lab_mlc as mlc;
#[cfg(feature = "nn")]
pub use skeg_lab_nn as nn;
#[cfg(feature = "plot")]
pub use skeg_lab_plot as plot;
#[cfg(feature = "regression")]
pub use skeg_lab_regression as regression;
#[cfg(feature = "rom")]
pub use skeg_lab_rom as rom;
#[cfg(feature = "sparse")]
pub use skeg_lab_sparse as sparse;
#[cfg(feature = "spectral")]
pub use skeg_lab_spectral as spectral;
#[cfg(feature = "sysid")]
pub use skeg_lab_sysid as sysid;

/// `use skeg_lab::prelude::*;` for the most common items.
pub mod prelude {
    pub use skeg_lab_core::linalg::diag;
    pub use skeg_lab_core::prelude::*;

    #[cfg(feature = "control")]
    pub use skeg_lab_control::{
        StateSpace, TransferFunction, bode, lqe, lqr, lsim, margins, place,
    };
    #[cfg(feature = "decomp")]
    pub use skeg_lab_decomp::{Pca, RsvdOptions, Svd, randomized_svd};
    #[cfg(feature = "dynamics")]
    pub use skeg_lab_dynamics::{Dynamics, linearize, rk4, rk4_controlled};
    #[cfg(feature = "plot")]
    pub use skeg_lab_plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
    #[cfg(feature = "rom")]
    pub use skeg_lab_rom::{GalerkinRom, Pod};
    #[cfg(feature = "sparse")]
    pub use skeg_lab_sparse::{BpOptions, basis_pursuit, cosamp, lasso, rpca};
}
