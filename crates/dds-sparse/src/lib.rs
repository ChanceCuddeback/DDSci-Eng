//! Sparsity and compressed sensing (Brunton & Kutz, Chapter 3).
//!
//! | Module | Book section | Contents |
//! |---|---|---|
//! | [`prox`] | 3.7 | soft thresholding, singular value thresholding |
//! | [`bp`] | 3.2–3.4, 3.6 | basis pursuit and basis pursuit denoising (interior point) |
//! | [`l1`] | 3.5 | least absolute deviations (ADMM) |
//! | [`greedy`] | 3.3 | `CoSaMP`, orthogonal matching pursuit |
//! | [`lasso`](mod@lasso) | 3.5, 4.3–4.4 | LASSO and elastic net (scikit-learn objectives), K-fold CV, debiasing, square-root LASSO |
//! | [`classify`] | 3.6 | sparse representation classification residuals |
//! | [`rpca`](mod@rpca) | 3.7 | robust PCA by principal component pursuit |
//! | [`sensors`] | 3.8 | QR-pivoted sparse sensor placement |
//!
//! The book solves its convex programs with CVX. Basis pursuit here uses
//! interior-point methods as CVX does; the equality-constrained solvers then finish
//! with an exact solve on the detected support and a dual certificate of optimality,
//! so their answers are exact to rounding when the certificate holds.

pub mod bp;
pub mod classify;
pub mod greedy;
pub mod l1;
pub mod lasso;
pub mod prox;
pub mod rpca;
pub mod sensors;

pub use bp::{BpOptions, basis_pursuit};
pub use classify::class_residuals;
pub use greedy::{GreedySolution, cosamp, omp};
pub use l1::{AdmmOptions, L1Solution, l1_regression};
pub use lasso::{
    LassoCv, LassoFit, LassoOptions, SqrtLasso, debias, elastic_net, lasso, lasso_cv, sqrt_lasso,
};
pub use prox::{shrink, soft_threshold, svt};
pub use rpca::{Rpca, RpcaOptions, rpca};
pub use sensors::{qr_sensors, reconstruct};
