//! Fixed-step Runge–Kutta integration.

use skeg_lab_core::Mat;

use crate::Dynamics;

/// A sampled trajectory.
#[derive(Clone, Debug)]
pub struct Trajectory {
    /// Sample times, length `N`.
    pub t: Vec<f64>,
    /// States, one per row: `N × n`.
    pub x: Vec<Vec<f64>>,
}

impl Trajectory {
    /// One state component over time.
    pub fn component(&self, i: usize) -> Vec<f64> {
        self.x.iter().map(|s| s[i]).collect()
    }

    /// Snapshot matrix with states as **columns** (`n × N`), the layout used by DMD and `SINDy`.
    pub fn snapshots(&self) -> Mat {
        let n = self.x.first().map_or(0, Vec::len);
        Mat::from_fn(n, self.x.len(), |i, k| self.x[k][i])
    }
}

/// One classical RK4 step of size `dt` with input `u` held constant over the step.
pub fn rk4_step<D: Dynamics + ?Sized>(sys: &D, t: f64, x: &[f64], u: &[f64], dt: f64) -> Vec<f64> {
    // out = x + h * k
    fn axpy(out: &mut [f64], x: &[f64], h: f64, k: &[f64]) {
        for ((o, &xi), &ki) in out.iter_mut().zip(x).zip(k) {
            *o = xi + h * ki;
        }
    }
    let n = x.len();
    let (mut k1, mut k2, mut k3, mut k4) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut tmp = vec![0.0; n];
    sys.rhs(t, x, u, &mut k1);
    axpy(&mut tmp, x, 0.5 * dt, &k1);
    sys.rhs(t + 0.5 * dt, &tmp, u, &mut k2);
    axpy(&mut tmp, x, 0.5 * dt, &k2);
    sys.rhs(t + 0.5 * dt, &tmp, u, &mut k3);
    axpy(&mut tmp, x, dt, &k3);
    sys.rhs(t + dt, &tmp, u, &mut k4);
    x.iter()
        .zip(k1.iter().zip(&k2).zip(k3.iter().zip(&k4)))
        .map(|(xi, ((a, b), (c, d)))| xi + dt / 6.0 * (a + 2.0 * b + 2.0 * c + d))
        .collect()
}

/// Integrate an autonomous (or zero-input) system from `x0` for `steps` steps of `dt`.
/// The returned trajectory has `steps + 1` samples, including `x0`.
pub fn rk4<D: Dynamics + ?Sized>(sys: &D, x0: &[f64], dt: f64, steps: usize) -> Trajectory {
    let u = vec![0.0; sys.input_dim()];
    rk4_controlled(sys, x0, dt, steps, |_, _| u.clone())
}

/// Integrate with a feedback/feedforward input `u = policy(t, x)`, evaluated once per step.
///
/// # Panics
///
/// If `x0.len()` differs from [`Dynamics::state_dim`].
pub fn rk4_controlled<D, P>(sys: &D, x0: &[f64], dt: f64, steps: usize, mut policy: P) -> Trajectory
where
    D: Dynamics + ?Sized,
    P: FnMut(f64, &[f64]) -> Vec<f64>,
{
    assert_eq!(x0.len(), sys.state_dim(), "x0 has wrong dimension");
    let mut t = Vec::with_capacity(steps + 1);
    let mut x = Vec::with_capacity(steps + 1);
    t.push(0.0);
    x.push(x0.to_vec());
    for k in 0..steps {
        let tk = k as f64 * dt;
        let u = policy(tk, &x[k]);
        let next = rk4_step(sys, tk, &x[k], &u, dt);
        t.push(tk + dt);
        x.push(next);
    }
    Trajectory { t, x }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    struct Decay(f64);
    impl Dynamics for Decay {
        fn state_dim(&self) -> usize {
            1
        }
        fn rhs(&self, _t: f64, x: &[f64], _u: &[f64], dx: &mut [f64]) {
            dx[0] = -self.0 * x[0];
        }
    }

    #[test]
    fn exponential_decay() {
        let traj = rk4(&Decay(2.0), &[1.0], 0.01, 100);
        assert_eq!(traj.t.len(), 101);
        assert_relative_eq!(traj.x[100][0], (-2.0f64).exp(), max_relative = 1e-8);
    }
}
