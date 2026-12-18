//! Benchmark systems.

use crate::Dynamics;

/// Lorenz system. Defaults are the chaotic parameters `σ = 10, ρ = 28, β = 8/3`.
#[derive(Clone, Copy, Debug)]
pub struct Lorenz {
    pub sigma: f64,
    pub rho: f64,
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
    pub g: f64,
    pub length: f64,
    pub mass: f64,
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
/// `m`: pendulum mass, `cart_mass` (`M`), `length` (`L`), `damping` (`δ`) on the cart.
#[derive(Clone, Copy, Debug)]
pub struct CartPendulum {
    pub m: f64,
    pub cart_mass: f64,
    pub length: f64,
    pub g: f64,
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
    use super::*;
    use crate::rk4;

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
        CartPendulum::default().rhs(0.0, &[0.0, 0.0, std::f64::consts::PI, 0.0], &[0.0], &mut dx);
        assert!(dx.iter().all(|v| v.abs() < 1e-12));
    }
}
