//! Umbrella crate for the `dds` toolkit: depend on this one crate and pick
//! modules with Cargo features (all on by default).
//!
//! | Module | Crate | Book chapter |
//! |---|---|---|
//! | [`core`] | `dds-core` | shared types, grids, image I/O |
//! | `decomp` | `dds-decomp` | 1: SVD, PCA, randomized SVD |
//! | `spectral` | `dds-spectral` | 2: Fourier series, FFT, spectral PDEs, spectrograms, wavelets |
//! | `sparse` | `dds-sparse` | 3: compressed sensing, LASSO, robust PCA, sensor placement |
//! | `regression` | `dds-regression` | 4: curve fitting, optimizers, ridge/Huber, cross-validation, AIC/BIC |
//! | `classify` | `dds-classify` | 5: k-means, dendrograms, GMM/EM, LDA/QDA, SVM, trees and random forests |
//! | `dynamics` | `dds-dynamics` | ODEs, benchmark systems |
//! | `control` | `dds-control` | 8: state space, LQR, Kalman, Riccati, Lyapunov, lsim |
//! | `sysid` | `dds-sysid` | 7, 9: DMD, `SINDy`, EDMD, HAVOK, ERA/OKID |
//! | `nn` | `dds-nn` | 6: dense/conv/pool layers, backpropagation, SGD/momentum/Adam |
//! | `mlc` | `dds-mlc` | 10: genetic algorithms, extremum-seeking control |
//! | `rom` | `dds-rom` | 11: POD, Galerkin reduced-order models, symmetry alignment |
//! | `interp` | `dds-interp` | 12: gappy POD, sensor selection, DEIM / Q-DEIM |
//! | `plot` | `dds-plot` | figures |
//!
//! In another project:
//! ```toml
//! [dependencies]
//! dds = { path = "../DDSci-Eng/crates/dds", default-features = false, features = ["decomp", "plot"] }
//! ```

pub use dds_core as core;
pub use dds_core::{Error, Mat, MatRef, Result, faer};

#[cfg(feature = "classify")]
pub use dds_classify as classify;
#[cfg(feature = "control")]
pub use dds_control as control;
#[cfg(feature = "decomp")]
pub use dds_decomp as decomp;
#[cfg(feature = "dynamics")]
pub use dds_dynamics as dynamics;
#[cfg(feature = "interp")]
pub use dds_interp as interp;
#[cfg(feature = "mlc")]
pub use dds_mlc as mlc;
#[cfg(feature = "nn")]
pub use dds_nn as nn;
#[cfg(feature = "plot")]
pub use dds_plot as plot;
#[cfg(feature = "regression")]
pub use dds_regression as regression;
#[cfg(feature = "rom")]
pub use dds_rom as rom;
#[cfg(feature = "sparse")]
pub use dds_sparse as sparse;
#[cfg(feature = "spectral")]
pub use dds_spectral as spectral;
#[cfg(feature = "sysid")]
pub use dds_sysid as sysid;

/// `use dds::prelude::*;` for the most common items.
pub mod prelude {
    pub use dds_core::linalg::diag;
    pub use dds_core::prelude::*;

    #[cfg(feature = "control")]
    pub use dds_control::{StateSpace, TransferFunction, bode, lqe, lqr, lsim, margins, place};
    #[cfg(feature = "decomp")]
    pub use dds_decomp::{Pca, RsvdOptions, Svd, randomized_svd};
    #[cfg(feature = "dynamics")]
    pub use dds_dynamics::{Dynamics, linearize, rk4, rk4_controlled};
    #[cfg(feature = "plot")]
    pub use dds_plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
    #[cfg(feature = "rom")]
    pub use dds_rom::{GalerkinRom, Pod};
    #[cfg(feature = "sparse")]
    pub use dds_sparse::{BpOptions, basis_pursuit, cosamp, lasso, rpca};
}
