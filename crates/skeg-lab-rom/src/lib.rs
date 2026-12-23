//! Reduced-order models (Brunton & Kutz, Ch. 11, 1st edition).
//!
//! | Module | Book section | Contents |
//! |---|---|---|
//! | [`pod`] | 11.2 | [`Pod`]: SVD of a snapshot matrix (real or complex), energy and rank selection, projection |
//! | [`galerkin`] | 11.2–11.3 | [`GalerkinRom`]: Galerkin projection of `u_t = L u + γ |u|² u` onto POD modes, [`CubicTensor`] |
//! | [`quadrature`] | 11.4 | trapezoid and Simpson weights for quadrature-weighted POD |
//! | [`special`] | 11.2 | Gauss–Hermite functions, the harmonic oscillator's eigenmodes |
//! | [`symmetry`] | 11.5 | center of mass, spectral shifts, aligning translating data |
//!
//! Snapshot matrices hold **states as columns** (`n × m`, Eq. 11.16). Complex data,
//! such as the Schrödinger solutions of Sections 11.2–11.3, use `faer::Mat<C64>`; the
//! full-order solvers for those live in `skeg_lab_spectral::Schrodinger`.

pub mod galerkin;
pub mod pod;
pub mod quadrature;
pub mod special;
pub mod symmetry;

pub use galerkin::{CubicTensor, GalerkinRom, apply_columns, reduce_operator};
pub use pod::Pod;
pub use quadrature::{simpson_weights, trapezoid_weights};
pub use special::gauss_hermite;
pub use symmetry::{align_translation, center_of_mass, shift_periodic};

pub use skeg_lab_spectral::CMat;
