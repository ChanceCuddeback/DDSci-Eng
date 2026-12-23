//! Runs a model that was found in data, such as with `SINDy`.
//!
//! `skeg-lab` finds the terms on a computer. This only computes them, for a prediction or a
//! simulation on the chip.
//!
//! ```
//! use skeg::{nalgebra::{Matrix1x2, Matrix2, Vector2}, polynomial::PolynomialModel, sim::rk4};
//!
//! // dx/dt = -x + 2 x y and dy/dt = 0.5 y.
//! let model = PolynomialModel::new(
//!     [[1, 0], [1, 1], [0, 1]],
//!     skeg::nalgebra::Matrix3x2::new(
//!         -1.0_f32, 0.0, // x
//!         2.0, 0.0, //      x y
//!         0.0, 0.5, //      y
//!     ),
//! );
//! assert_eq!(model.rates(&Vector2::new(3.0, 1.0)), Vector2::new(3.0, 0.5));
//! let later = rk4(|x| model.rates(x), &Vector2::new(3.0, 1.0), 0.01);
//! # assert!(later[0] > 3.0);
//! ```

use nalgebra::{SMatrix, SVector};

use crate::real::Real;

/// `dx/dt` as a sum of `P` terms, each of which is a product of powers of the `N` elements of `x`.
///
/// Leave out terms without any coefficient, because each one takes time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolynomialModel<T, const N: usize, const P: usize> {
    powers: [[u8; N]; P],
    coefficients: SMatrix<T, P, N>,
}

impl<T: Real, const N: usize, const P: usize> PolynomialModel<T, N, P> {
    /// Each row of both belongs to one term. `powers` says how often each element of the state is in
    /// it, and `coefficients` how much of it goes into the rate of each element.
    pub const fn new(powers: [[u8; N]; P], coefficients: SMatrix<T, P, N>) -> Self {
        Self {
            powers,
            coefficients,
        }
    }

    /// How fast the state changes, per second.
    pub fn rates(&self, state: &SVector<T, N>) -> SVector<T, N> {
        let mut rates = SVector::<T, N>::zeros();
        for (powers, row) in self.powers.iter().zip(self.coefficients.row_iter()) {
            let mut term = T::one();
            for (x, power) in state.iter().zip(powers) {
                for _ in 0..*power {
                    term *= *x;
                }
            }
            for (rate, coefficient) in rates.iter_mut().zip(row.iter()) {
                *rate += *coefficient * term;
            }
        }
        rates
    }
}
