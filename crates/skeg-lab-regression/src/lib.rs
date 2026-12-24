//! Regression and model selection (Brunton & Kutz, Chapter 4).
//!
//! | Module | Book section | Contents |
//! |---|---|---|
//! | [`curve_fit`] | 4.1 | polynomial bases, line fits in the `E∞`, `E₁`, `E₂` norms |
//! | [`optim`] | 4.2 | Nelder–Mead (`fminsearch`), Brent line search, steepest descent, L-BFGS |
//! | [`robust`] | 4.4 | ridge and Huber regression (scikit-learn objectives) |
//! | [`cv`] | 4.6 | k-fold splits, row selection |
//! | [`info`] | 4.7 | KL divergence, AIC/BIC, autoregressive fits |
//!
//! The LASSO, the elastic net (Section 4.4) and the square-root LASSO (Section 4.3)
//! live in `skeg-lab-sparse`, with the other L1 solvers.

pub mod curve_fit;
pub mod cv;
pub mod info;
pub mod optim;
pub mod robust;

pub use curve_fit::{FitNorm, line_fit, polyval, vandermonde};
pub use cv::{Fold, kfold, select_rows};
pub use info::{ArFit, aic, ar_fit, bic, kl_divergence};
pub use optim::{
    DescentPath, LbfgsOptions, Minimum, NelderMeadOptions, brent, coordinate_search,
    gradient_descent, lbfgs, nelder_mead,
};
pub use robust::{HuberFit, HuberOptions, LinearFit, huber, ridge};
