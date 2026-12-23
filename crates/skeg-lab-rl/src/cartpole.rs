//! Cart-pole balancing on the book's cart-pendulum model.

use std::f64::consts::PI;

use rand::{Rng, RngExt};
use skeg_lab_dynamics::rk4_step;
use skeg_lab_dynamics::systems::CartPendulum;

use crate::env::{DiscreteActions, Environment, Step};

/// Keep the pendulum upright by pushing the cart left or right.
///
/// The task follows Gymnasium's `CartPole-v1`: two actions (push left, push right)
/// with a fixed force, reward 1 per step while alive, termination when the pole
/// leans past `angle_limit` or the cart leaves `±x_limit`, and truncation at
/// `max_steps`. The physics are the book's [`CartPendulum`] (Ch. 8), not Gym's
/// model, so the default force and limits are scaled to its longer arm.
///
/// Observations are `[x, ẋ, θ − π, θ̇]`: the angle is measured from upright.
#[derive(Clone, Debug)]
pub struct CartPole {
    /// Plant parameters.
    pub plant: CartPendulum,
    /// Magnitude of the push force.
    pub force: f64,
    /// Control period: the force is held for one RK4 step of this length.
    pub dt: f64,
    /// Termination threshold on `|θ − π|`, in radians.
    pub angle_limit: f64,
    /// Termination threshold on `|x|`.
    pub x_limit: f64,
    /// Episodes are truncated after this many steps.
    pub max_steps: usize,
    /// Initial states are drawn uniformly from `±init_spread` around upright.
    pub init_spread: f64,
    state: [f64; 4],
    steps: usize,
    done: bool,
}

impl Default for CartPole {
    fn default() -> Self {
        Self {
            plant: CartPendulum::default(),
            force: 20.0,
            dt: 0.02,
            angle_limit: 12f64.to_radians(),
            x_limit: 2.4,
            max_steps: 500,
            init_spread: 0.05,
            state: [0.0, 0.0, PI, 0.0],
            steps: 0,
            done: true,
        }
    }
}

impl CartPole {
    /// Current plant state `[x, ẋ, θ, θ̇]` with `θ = π` upright.
    pub fn state(&self) -> [f64; 4] {
        self.state
    }

    fn observation(&self) -> Vec<f64> {
        let [x, v, th, w] = self.state;
        vec![x, v, th - PI, w]
    }
}

impl Environment for CartPole {
    type Action = usize;

    fn observation_dim(&self) -> usize {
        4
    }

    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        let s = self.init_spread;
        let mut draw = || rng.random_range(-s..=s);
        self.state = [draw(), draw(), PI + draw(), draw()];
        self.steps = 0;
        self.done = false;
        self.observation()
    }

    /// # Panics
    ///
    /// If `action` is not 0 or 1, or the episode has ended.
    fn step(&mut self, action: usize) -> Step {
        assert!(!self.done, "step called on a finished episode; call reset");
        let u = match action {
            0 => -self.force,
            1 => self.force,
            _ => panic!("CartPole action must be 0 or 1, got {action}"),
        };
        let next = rk4_step(&self.plant, 0.0, &self.state, &[u], self.dt);
        self.state = [next[0], next[1], next[2], next[3]];
        self.steps += 1;

        let terminated =
            self.state[0].abs() > self.x_limit || (self.state[2] - PI).abs() > self.angle_limit;
        let truncated = !terminated && self.steps >= self.max_steps;
        self.done = terminated || truncated;
        Step {
            observation: self.observation(),
            reward: 1.0,
            terminated,
            truncated,
        }
    }
}

impl DiscreteActions for CartPole {
    fn num_actions(&self) -> usize {
        2
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn falls_over_without_control() {
        let mut env = CartPole::default();
        let mut rng = StdRng::seed_from_u64(1);
        env.reset(&mut rng);
        let mut n = 0;
        loop {
            // Alternate pushes so the cart stays put; the pole still falls.
            let s = env.step(n % 2);
            n += 1;
            if s.done() {
                assert!(s.terminated, "pole should fall before the time limit");
                break;
            }
        }
        assert!(n < 500);
    }

    #[test]
    fn bang_bang_lqr_balances() {
        // Pushing in the direction of the LQR command (u = −Kx, with only its sign
        // kept) survives the whole episode, so the task is solvable with these limits.
        use skeg_lab_control::lqr;
        use skeg_lab_core::Mat;

        let mut env = CartPole::default();
        let (a, b) = env.plant.linear_model(true);
        let q = Mat::identity(4, 4);
        let r = Mat::from_fn(1, 1, |_, _| 1.0);
        let k = lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref())
            .expect("cart-pole is stabilizable")
            .k;

        let mut rng = StdRng::seed_from_u64(2);
        let mut obs = env.reset(&mut rng);
        for _ in 0..500 {
            // Observations are already deviations from upright.
            let u: f64 = -(0..4).map(|j| k[(0, j)] * obs[j]).sum::<f64>();
            let s = env.step(usize::from(u > 0.0));
            assert!(!s.terminated, "fell at state {:?}", env.state());
            obs = s.observation;
            if s.truncated {
                return;
            }
        }
        panic!("episode should truncate at max_steps");
    }

    #[test]
    #[should_panic(expected = "call reset")]
    fn step_after_done_panics() {
        let mut env = CartPole::default();
        env.step(0);
    }
}
