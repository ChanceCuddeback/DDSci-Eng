//! Sutton & Barto's short corridor with switched actions (Example 13.1).

use rand::Rng;

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};

/// Action index: move left.
pub const LEFT: usize = 0;
/// Action index: move right.
pub const RIGHT: usize = 1;

/// Three non-terminal cells and a goal: `0 1 2 G`. Each step costs −1.
///
/// In cell 1 the actions are **reversed** (right moves left and vice versa); left
/// in cell 0 stays put. The agent's features cannot tell the cells apart, so any
/// deterministic policy never finishes: the best policy is stochastic, moving
/// right with probability `2 − √2 ≈ 0.586` for an expected return of about −11.6.
/// Action-value methods with ε-greedy policies cannot represent it; policy
/// gradient methods can.
#[derive(Clone, Debug)]
pub struct ShortCorridor {
    /// Episodes are truncated after this many steps.
    pub max_steps: usize,
    state: usize,
    steps: usize,
    done: bool,
}

impl Default for ShortCorridor {
    fn default() -> Self {
        Self {
            max_steps: 1000,
            state: 0,
            steps: 0,
            done: true,
        }
    }
}

impl ShortCorridor {
    /// Optimal probability of moving right, `2 − √2`.
    pub const OPTIMAL_P_RIGHT: f64 = 2.0 - std::f64::consts::SQRT_2;

    /// Expected return from the start when moving right with probability `p`
    /// (Bellman equations for the three cells solved in closed form).
    ///
    /// # Panics
    ///
    /// If `p` is not strictly between 0 and 1 (the goal is never reached).
    pub fn expected_return(p: f64) -> f64 {
        assert!(p > 0.0 && p < 1.0, "p must be in (0, 1)");
        // v0 = −1 + p v1 + (1−p) v0;  v1 = −1 + p v0 + (1−p) v2;  v2 = −1 + (1−p) v1.
        2.0 * (2.0 - p) / (p * p - p)
    }
}

impl Environment for ShortCorridor {
    type Action = usize;

    /// A constant `[1.0]`: the observation carries no information about the cell.
    fn observation_dim(&self) -> usize {
        1
    }

    fn reset<R: Rng + ?Sized>(&mut self, _rng: &mut R) -> Vec<f64> {
        self.state = 0;
        self.steps = 0;
        self.done = false;
        vec![1.0]
    }

    /// # Panics
    ///
    /// If `action` is not [`LEFT`] or [`RIGHT`], or the episode has ended.
    fn step(&mut self, action: usize) -> Step {
        assert!(!self.done, "step called on a finished episode; call reset");
        assert!(action == LEFT || action == RIGHT, "action must be 0 or 1");
        let right = action == RIGHT;
        self.state = match (self.state, right) {
            (0, false) | (1, true) => 0,
            (0, true) | (2, false) => 1,
            (1, false) => 2,
            (2, true) => 3,
            (s, _) => unreachable!("stepping from terminal cell {s}"),
        };
        self.steps += 1;
        let terminated = self.state == 3;
        let truncated = !terminated && self.steps >= self.max_steps;
        self.done = terminated || truncated;
        Step {
            observation: vec![1.0],
            reward: -1.0,
            terminated,
            truncated,
        }
    }
}

impl DiscreteActions for ShortCorridor {
    fn num_actions(&self) -> usize {
        2
    }
}

impl DiscreteStates for ShortCorridor {
    /// Four cells, including the goal. Learners that must not see the cell (the
    /// point of the example) should ignore this and use the observation.
    fn num_states(&self) -> usize {
        4
    }

    fn state(&self) -> usize {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_form_optimum() {
        let p = ShortCorridor::OPTIMAL_P_RIGHT;
        let v = ShortCorridor::expected_return(p);
        assert!((v + 11.657).abs() < 1e-3, "v* = {v}");
        // It is a maximum.
        assert!(ShortCorridor::expected_return(p - 0.01) < v);
        assert!(ShortCorridor::expected_return(p + 0.01) < v);
    }

    #[test]
    fn always_right_never_finishes() {
        let mut env = ShortCorridor::default();
        env.reset(&mut <rand::rngs::Xoshiro256PlusPlus as rand::SeedableRng>::seed_from_u64(0));
        let mut last = env.step(RIGHT);
        while !last.done() {
            last = env.step(RIGHT);
        }
        assert!(last.truncated);
    }
}
