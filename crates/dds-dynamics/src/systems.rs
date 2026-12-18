//! Benchmark systems.

use dds_core::Mat;

use crate::Dynamics;

/// Lorenz system. Defaults are the chaotic parameters `σ = 10, ρ = 28, β = 8/3`.
#[derive(Clone, Copy, Debug)]
pub struct Lorenz {
    /// Prandtl number `σ`.
    pub sigma: f64,
    /// Rayleigh number `ρ`.
    pub rho: f64,
    /// Geometric factor `β`.
    pub beta: f64,
}

impl Default for Lorenz {
    fn default() -> Self {
        Self {
            sigma: 10.0,
            rho: 28.0,
            beta: 8.0 / 3.0,
        }
    }
}

impl Dynamics for Lorenz {
    fn state_dim(&self) -> usize {
        3
    }
    fn rhs(&self, _t: f64, x: &[f64], _u: &[f64], dx: &mut [f64]) {
        dx[0] = self.sigma * (x[1] - x[0]);
        dx[1] = x[0] * (self.rho - x[2]) - x[1];
        dx[2] = x[0] * x[1] - self.beta * x[2];
    }
}

/// Damped, torque-driven pendulum. State `[θ, θ̇]` with `θ = 0` hanging down; input: torque.
#[derive(Clone, Copy, Debug)]
pub struct Pendulum {
    /// Gravitational acceleration (positive, pointing down).
    pub g: f64,
    /// Rod length.
    pub length: f64,
    /// Bob mass.
    pub mass: f64,
    /// Viscous damping coefficient on `θ̇`.
    pub damping: f64,
}

impl Default for Pendulum {
    fn default() -> Self {
        Self {
            g: 9.81,
            length: 1.0,
            mass: 1.0,
            damping: 0.0,
        }
    }
}

impl Dynamics for Pendulum {
    fn state_dim(&self) -> usize {
        2
    }
    fn input_dim(&self) -> usize {
        1
    }
    fn rhs(&self, _t: f64, x: &[f64], u: &[f64], dx: &mut [f64]) {
        let ml2 = self.mass * self.length * self.length;
        let torque = u.first().copied().unwrap_or(0.0);
        dx[0] = x[1];
        dx[1] = -self.g / self.length * x[0].sin() - self.damping * x[1] + torque / ml2;
    }
}

/// Pendulum on a cart, the model from the book's control chapter.
///
/// State `[x, ẋ, θ, θ̇]` with `θ = π` pendulum **up**; input: force on the cart.
#[derive(Clone, Copy, Debug)]
pub struct CartPendulum {
    /// Pendulum mass `m`.
    pub m: f64,
    /// Cart mass `M`.
    pub cart_mass: f64,
    /// Pendulum arm length `L`.
    pub length: f64,
    /// Gravitational acceleration; the book uses `g = −10`.
    pub g: f64,
    /// Damping `δ` on the cart.
    pub damping: f64,
}

impl Default for CartPendulum {
    fn default() -> Self {
        Self {
            m: 1.0,
            cart_mass: 5.0,
            length: 2.0,
            g: -10.0,
            damping: 1.0,
        }
    }
}

impl CartPendulum {
    /// Analytic linearization about the pendulum-up (`up = true`, `θ = π`) or
    /// pendulum-down (`θ = 0`) fixed point. Returns `(A, B)`.
    ///
    /// This is the exact Jacobian of [`Dynamics::rhs`]. It differs from the book's
    /// Eq. 8.68 in one entry: `∂v̇/∂θ = −mg/M` at **both** fixed points (it comes from
    /// `cos θ sin θ`, whose derivative `cos 2θ` is 1 at 0 and π), whereas the book
    /// writes `b·mg/M`. See [`CartPendulum::book_linear_model`].
    pub fn linear_model(&self, up: bool) -> (Mat, Mat) {
        let (mut a, b) = self.book_linear_model(up);
        a[(1, 2)] = -self.m * self.g / self.cart_mass;
        (a, b)
    }

    /// Eq. 8.68 exactly as printed in the book (and used by its MATLAB/Python code),
    /// with `b = 1` for pendulum up and `b = −1` for down. Use this to reproduce the
    /// book's numbers; use [`CartPendulum::linear_model`] for the true Jacobian.
    pub fn book_linear_model(&self, up: bool) -> (Mat, Mat) {
        let (m, mc, l, g, d) = (self.m, self.cart_mass, self.length, self.g, self.damping);
        let b = if up { 1.0 } else { -1.0 };
        let a = [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -d / mc, b * m * g / mc, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, -b * d / (mc * l), -b * (m + mc) * g / (mc * l), 0.0],
        ];
        let bv = [0.0, 1.0 / mc, 0.0, b / (mc * l)];
        (
            Mat::from_fn(4, 4, |i, j| a[i][j]),
            Mat::from_fn(4, 1, |i, _| bv[i]),
        )
    }
}

impl Dynamics for CartPendulum {
    fn state_dim(&self) -> usize {
        4
    }
    fn input_dim(&self) -> usize {
        1
    }
    fn rhs(&self, _t: f64, x: &[f64], u: &[f64], dx: &mut [f64]) {
        let (m, mc, l, g, d) = (self.m, self.cart_mass, self.length, self.g, self.damping);
        let u = u.first().copied().unwrap_or(0.0);
        let (sy, cy) = x[2].sin_cos();
        let den = m * l * l * (mc + m * (1.0 - cy * cy));
        dx[0] = x[1];
        dx[1] = (1.0 / den)
            * (-m * m * l * l * g * cy * sy + m * l * l * (m * l * x[3] * x[3] * sy - d * x[1]))
            + m * l * l * (1.0 / den) * u;
        dx[2] = x[3];
        dx[3] = (1.0 / den)
            * ((m + mc) * m * g * l * sy - m * l * cy * (m * l * x[3] * x[3] * sy - d * x[1]))
            - m * l * cy * (1.0 / den) * u;
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::{linearize, rk4};

    #[test]
    fn lorenz_stays_on_attractor() {
        let traj = rk4(&Lorenz::default(), &[-8.0, 8.0, 27.0], 0.001, 20_000);
        let last = traj.x.last().unwrap();
        assert!(last.iter().all(|v| v.is_finite() && v.abs() < 60.0));
    }

    #[test]
    fn undamped_pendulum_conserves_energy() {
        let p = Pendulum::default();
        let energy = |x: &[f64]| 0.5 * x[1] * x[1] - p.g / p.length * x[0].cos();
        let traj = rk4(&p, &[1.0, 0.0], 0.001, 10_000);
        assert!((energy(&traj.x[0]) - energy(traj.x.last().unwrap())).abs() < 1e-8);
    }

    #[test]
    fn cart_pendulum_upright_is_equilibrium() {
        let mut dx = [0.0; 4];
        CartPendulum::default().rhs(0.0, &[0.0, 0.0, PI, 0.0], &[0.0], &mut dx);
        assert!(dx.iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn numeric_jacobian_matches_analytic_model() {
        let sys = CartPendulum::default();
        for (up, theta) in [(true, PI), (false, 0.0)] {
            let (a_num, b_num) = linearize(&sys, &[0.0, 0.0, theta, 0.0], &[0.0]);
            let (a, b) = sys.linear_model(up);
            let err = (&a_num - &a).norm_l2() + (&b_num - &b).norm_l2();
            assert!(err < 1e-8, "up = {up}: error {err:e}");
        }
    }

    #[test]
    fn book_model_differs_only_in_one_entry_when_up() {
        let sys = CartPendulum::default();
        let (a, _) = sys.linear_model(true);
        let (a_book, _) = sys.book_linear_model(true);
        let diff = &a - &a_book;
        assert!((diff[(1, 2)] - 4.0).abs() < 1e-12); // +2 vs −2 with the default parameters
        assert!((diff.norm_l2() - 4.0).abs() < 1e-12);
        // Pendulum down: the book is exact.
        let (a, _) = sys.linear_model(false);
        let (a_book, _) = sys.book_linear_model(false);
        assert!((&a - &a_book).norm_l2() < 1e-14);
    }
}
