//! Linear control theory (Brunton & Kutz, Ch. 8).
//!
//! * [`StateSpace`]: continuous-time LTI model `ẋ = Ax + Bu`, `y = Cx + Du`.
//! * [`ctrb`], [`obsv`]: controllability/observability matrices and rank tests.
//!
//! Planned (good exercises to implement yourself): pole placement, LQR via the
//! continuous algebraic Riccati equation, Kalman filter / LQE, LQG, Gramians and
//! balanced truncation, discretization (zero-order hold).

use dds_core::linalg::{hstack, rank, vstack};
use dds_core::{C64, Error, Mat, Result};

/// Continuous-time linear time-invariant system.
#[derive(Clone, Debug)]
pub struct StateSpace {
    pub a: Mat,
    pub b: Mat,
    pub c: Mat,
    pub d: Mat,
}

impl StateSpace {
    /// Build and dimension-check a model: `A: n×n`, `B: n×q`, `C: p×n`, `D: p×q`.
    pub fn new(a: Mat, b: Mat, c: Mat, d: Mat) -> Result<Self> {
        let n = a.nrows();
        let dim_err = |m: &str| Err(Error::Dimension(m.to_string()));
        if a.ncols() != n {
            return dim_err("A must be square");
        }
        if b.nrows() != n {
            return dim_err("B must have as many rows as A");
        }
        if c.ncols() != n {
            return dim_err("C must have as many columns as A");
        }
        if d.nrows() != c.nrows() || d.ncols() != b.ncols() {
            return dim_err("D must be (rows of C) x (columns of B)");
        }
        Ok(Self { a, b, c, d })
    }

    /// Model with full-state output (`C = I`, `D = 0`).
    pub fn full_state(a: Mat, b: Mat) -> Result<Self> {
        let (n, q) = (a.nrows(), b.ncols());
        Self::new(a, b, Mat::identity(n, n), Mat::zeros(n, q))
    }

    pub fn n_states(&self) -> usize {
        self.a.nrows()
    }

    pub fn n_inputs(&self) -> usize {
        self.b.ncols()
    }

    pub fn n_outputs(&self) -> usize {
        self.c.nrows()
    }

    /// Eigenvalues of `A` (the open-loop poles).
    pub fn poles(&self) -> Result<Vec<C64>> {
        Ok(self.a.eigenvalues()?)
    }

    /// Asymptotically stable: all poles in the open left half-plane.
    pub fn is_stable(&self) -> Result<bool> {
        Ok(self.poles()?.iter().all(|l| l.re < 0.0))
    }

    pub fn is_controllable(&self) -> Result<bool> {
        Ok(rank(ctrb(&self.a, &self.b).as_ref(), None)? == self.n_states())
    }

    pub fn is_observable(&self) -> Result<bool> {
        Ok(rank(obsv(&self.a, &self.c).as_ref(), None)? == self.n_states())
    }

    /// Closed-loop dynamics matrix `A − BK` for state feedback `u = −Kx`.
    pub fn closed_loop(&self, k: &Mat) -> Mat {
        &self.a - &self.b * k
    }
}

/// Controllability matrix `[B  AB  A²B  …  Aⁿ⁻¹B]`.
pub fn ctrb(a: &Mat, b: &Mat) -> Mat {
    let n = a.nrows();
    let mut blocks = vec![b.clone()];
    for k in 1..n {
        let next = a * &blocks[k - 1];
        blocks.push(next);
    }
    hstack(&blocks.iter().map(|m| m.as_ref()).collect::<Vec<_>>())
}

/// Observability matrix `[C; CA; CA²; …; CAⁿ⁻¹]`.
pub fn obsv(a: &Mat, c: &Mat) -> Mat {
    let n = a.nrows();
    let mut blocks = vec![c.clone()];
    for k in 1..n {
        let next = &blocks[k - 1] * a;
        blocks.push(next);
    }
    vstack(&blocks.iter().map(|m| m.as_ref()).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double_integrator() -> StateSpace {
        let a = Mat::from_fn(2, 2, |i, j| if i == 0 && j == 1 { 1.0 } else { 0.0 });
        let b = Mat::from_fn(2, 1, |i, _| if i == 1 { 1.0 } else { 0.0 });
        let c = Mat::from_fn(1, 2, |_, j| if j == 0 { 1.0 } else { 0.0 });
        StateSpace::new(a, b, c, Mat::zeros(1, 1)).unwrap()
    }

    #[test]
    fn double_integrator_properties() {
        let sys = double_integrator();
        assert!(sys.is_controllable().unwrap());
        assert!(sys.is_observable().unwrap());
        assert!(!sys.is_stable().unwrap());
    }

    #[test]
    fn velocity_only_measurement_is_unobservable() {
        let mut sys = double_integrator();
        sys.c = Mat::from_fn(1, 2, |_, j| if j == 1 { 1.0 } else { 0.0 });
        assert!(!sys.is_observable().unwrap());
    }

    #[test]
    fn stabilizing_feedback() {
        // u = -Kx with K = [1, 2] gives a double pole at s = -1.
        let sys = double_integrator();
        let k = Mat::from_fn(1, 2, |_, j| [1.0, 2.0][j]);
        let cl = StateSpace::full_state(sys.closed_loop(&k), sys.b.clone()).unwrap();
        assert!(cl.is_stable().unwrap());
    }

    #[test]
    fn rejects_bad_dimensions() {
        assert!(StateSpace::full_state(Mat::zeros(2, 3), Mat::zeros(2, 1)).is_err());
    }
}
