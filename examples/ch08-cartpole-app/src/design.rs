//! Controller and estimator design from the user's settings.
//!
//! Everything here is cheap (4-state Riccati equations), so the app simply
//! redesigns whenever a setting changes.

use skeg_lab::control::{lqe, lqr};
use skeg_lab::core::C64;
use skeg_lab::core::linalg::{diag, eigenvalues};
use skeg_lab::dynamics::systems::CartPendulum;
use skeg_lab::{Error, Mat, MatRef, Result};

/// Which linearization of the cart-pendulum the controller is designed on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Model {
    /// Exact Jacobian of the nonlinear dynamics about the upright fixed point.
    #[default]
    Exact,
    /// Eq. 8.68 exactly as printed in the book (sign error in `A[1,2]` when up).
    Book,
}

impl Model {
    /// Every choice, in display order.
    pub const ALL: [Self; 2] = [Self::Exact, Self::Book];

    /// Short label for the UI.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Exact => "Exact Jacobian",
            Self::Book => "Book Eq. 8.68",
        }
    }

    /// Linear model `(A, B)` about the upright fixed point for the given parameters.
    pub fn linearize(self, cart: &CartPendulum) -> (Mat, Mat) {
        match self {
            Self::Exact => cart.linear_model(true),
            Self::Book => cart.book_linear_model(true),
        }
    }
}

/// LQR cost weights: `J = ∫ xᵀ diag(q) x + r u² dt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LqrWeights {
    /// State weights for `[x, v, θ, ω]`.
    pub q: [f64; 4],
    /// Control weight.
    pub r: f64,
}

impl Default for LqrWeights {
    /// The book's full-state example: `Q = I`, `R = 10⁻⁴`.
    fn default() -> Self {
        Self {
            q: [1.0; 4],
            r: 1e-4,
        }
    }
}

/// Optimal full-state feedback `u = −K (x − x_ref)`.
#[derive(Clone, Debug)]
pub struct Regulator {
    /// Gain, `1 × 4`.
    pub k: Mat,
    /// Closed-loop eigenvalues of `A − BK`, sorted.
    pub poles: Vec<C64>,
}

impl Regulator {
    /// Solve the LQR problem for `(A, B)` and the given weights.
    pub fn design(a: MatRef<'_>, b: MatRef<'_>, weights: &LqrWeights) -> Result<Self> {
        let sol = lqr(a, b, diag(&weights.q).as_ref(), diag(&[weights.r]).as_ref())?;
        let poles = eigenvalues((a - b * &sol.k).as_ref())?;
        Ok(Self { k: sol.k, poles })
    }
}

/// Which state variables the sensor measures (indices into `[x, v, θ, ω]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sensors(pub [bool; 4]);

impl Default for Sensors {
    /// The book's choice: cart position only.
    fn default() -> Self {
        Self([true, false, false, false])
    }
}

impl Sensors {
    /// Indices of the measured states.
    pub fn measured(self) -> impl Iterator<Item = usize> {
        self.0
            .into_iter()
            .enumerate()
            .filter_map(|(i, on)| on.then_some(i))
    }

    /// Number of measured states.
    pub fn count(self) -> usize {
        self.measured().count()
    }

    /// Measurement matrix `C` (`p × 4`) selecting the measured states.
    pub fn c_matrix(self) -> Mat {
        let rows: Vec<usize> = self.measured().collect();
        Mat::from_fn(rows.len(), 4, |i, j| if rows[i] == j { 1.0 } else { 0.0 })
    }
}

/// Kalman filter design inputs: the covariances the designer *assumes*.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KalmanWeights {
    /// Disturbance covariance `V_d = vd · I`.
    pub vd: f64,
    /// Measurement noise covariance `V_n = vn · I`.
    pub vn: f64,
    /// Which states are measured.
    pub sensors: Sensors,
}

impl Default for KalmanWeights {
    /// The book's LQG example: `V_d = 0.04 I`, `V_n = 0.0002`, cart position sensor.
    fn default() -> Self {
        Self {
            vd: 0.04,
            vn: 2e-4,
            sensors: Sensors::default(),
        }
    }
}

/// Steady-state Kalman filter `ż = Aẑ + Bu + K_f (y − Cẑ)`.
#[derive(Clone, Debug)]
pub struct Estimator {
    /// Measurement matrix, `p × 4`.
    pub c: Mat,
    /// Kalman gain, `4 × p`.
    pub kf: Mat,
    /// Estimator eigenvalues of `A − K_f C`, sorted.
    pub poles: Vec<C64>,
}

impl Estimator {
    /// Design the Kalman filter for `A` with the given covariances and sensors.
    ///
    /// Fails when no sensor is selected or the pair `(A, C)` is not detectable
    /// (for example, without a cart-position sensor the cart position is unobservable).
    pub fn design(a: MatRef<'_>, weights: &KalmanWeights) -> Result<Self> {
        let p = weights.sensors.count();
        if p == 0 {
            return Err(Error::InvalidArgument("select at least one sensor".into()));
        }
        let c = weights.sensors.c_matrix();
        let eye = Mat::identity(4, 4);
        let vd = diag(&[weights.vd; 4]);
        let vn = diag(&vec![weights.vn; p]);
        let kf = lqe(a, eye.as_ref(), c.as_ref(), vd.as_ref(), vn.as_ref())?.kf;
        let poles = eigenvalues((a - &kf * &c).as_ref())?;
        Ok(Self { c, kf, poles })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_regulator_matches_book_gain_on_cart_position() {
        let (a, b) = Model::Book.linearize(&CartPendulum::default());
        let reg = Regulator::design(a.as_ref(), b.as_ref(), &LqrWeights::default()).unwrap();
        assert!((reg.k[(0, 0)] + 100.0).abs() < 1e-8);
        assert!(reg.poles.iter().all(|p| p.re < 0.0));
    }

    #[test]
    fn sensors_build_selection_matrix() {
        let c = Sensors([true, false, true, false]).c_matrix();
        assert_eq!((c.nrows(), c.ncols()), (2, 4));
        assert!((c[(0, 0)] - 1.0).abs() < f64::EPSILON);
        assert!((c[(1, 2)] - 1.0).abs() < f64::EPSILON);
        assert!(c[(1, 0)].abs() < f64::EPSILON);
    }

    #[test]
    fn estimator_needs_cart_position_sensor() {
        let (a, _) = Model::Exact.linearize(&CartPendulum::default());
        let with_x = KalmanWeights::default();
        assert!(Estimator::design(a.as_ref(), &with_x).is_ok());
        // x never enters the dynamics: without measuring it, its mode (λ = 0)
        // is undetectable and the Riccati equation has no stabilizing solution.
        let angle_only = KalmanWeights {
            sensors: Sensors([false, false, true, false]),
            ..with_x
        };
        assert!(Estimator::design(a.as_ref(), &angle_only).is_err());
        let none = KalmanWeights {
            sensors: Sensors([false; 4]),
            ..with_x
        };
        assert!(Estimator::design(a.as_ref(), &none).is_err());
    }
}
