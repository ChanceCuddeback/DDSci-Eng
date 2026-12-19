//! The random walk of Sutton & Barto (Examples 6.2 and 7.1), the standard test
//! for prediction methods.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};

/// `n` non-terminal states in a row, with a terminal at each end. Every step
/// moves left or right with equal probability, regardless of the (single) action.
/// Episodes start in the middle. Exiting left pays `left_reward`, exiting right
/// pays `+1`; all other rewards are 0.
///
/// States `0..n` are the non-terminal cells, left to right; `n` is the left
/// terminal and `n + 1` the right terminal.
#[derive(Clone, Debug)]
pub struct RandomWalk {
    n: usize,
    left_reward: f64,
    rng: Xoshiro256PlusPlus,
    state: usize,
    done: bool,
}

impl RandomWalk {
    /// A walk with `n` non-terminal states.
    ///
    /// # Panics
    ///
    /// If `n` is zero or even (there must be a middle state).
    pub fn new(n: usize, left_reward: f64) -> Self {
        assert!(n % 2 == 1, "random walk needs an odd number of states");
        Self {
            n,
            left_reward,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            state: n / 2,
            done: true,
        }
    }

    /// The 19-state walk with rewards −1 / +1 used for n-step TD and TD(λ)
    /// (S&B Figs. 7.2, 12.3, 12.6).
    pub fn nineteen() -> Self {
        Self::new(19, -1.0)
    }

    /// Number of non-terminal states.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Always `false`: a walk has at least one state.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// True values `v(s)` of the non-terminal states (with `γ = 1`). The value
    /// is linear in position, interpolating the terminal rewards.
    pub fn true_values(&self) -> Vec<f64> {
        (0..self.n)
            .map(|i| {
                let p_right = (i + 1) as f64 / (self.n + 1) as f64;
                p_right + (1.0 - p_right) * self.left_reward
            })
            .collect()
    }

    /// Root-mean-square error of `values` over the non-terminal states.
    pub fn rms_error(&self, values: &[f64]) -> f64 {
        let truth = self.true_values();
        let sq: f64 = truth.iter().zip(values).map(|(t, v)| (t - v).powi(2)).sum();
        (sq / self.n as f64).sqrt()
    }
}

impl Environment for RandomWalk {
    type Action = usize;

    /// `[position]`, the state index as a float.
    fn observation_dim(&self) -> usize {
        1
    }

    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.state = self.n / 2;
        self.done = false;
        vec![self.state as f64]
    }

    /// The action is ignored.
    ///
    /// # Panics
    ///
    /// If the episode has ended.
    fn step(&mut self, _action: usize) -> Step {
        assert!(!self.done, "step called on a finished episode; call reset");
        let right = self.rng.random_bool(0.5);
        let (next, reward) = match (self.state, right) {
            (0, false) => (self.n, self.left_reward),
            (s, true) if s + 1 == self.n => (self.n + 1, 1.0),
            (s, true) => (s + 1, 0.0),
            (s, false) => (s - 1, 0.0),
        };
        self.state = next;
        self.done = next >= self.n;
        Step {
            observation: vec![next as f64],
            reward,
            terminated: self.done,
            truncated: false,
        }
    }
}

impl DiscreteActions for RandomWalk {
    fn num_actions(&self) -> usize {
        1
    }
}

impl DiscreteStates for RandomWalk {
    fn num_states(&self) -> usize {
        self.n + 2
    }

    fn state(&self) -> usize {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;

    use super::*;

    #[test]
    fn true_values_are_linear() {
        let w = RandomWalk::new(5, 0.0);
        let v = w.true_values();
        for (got, want) in v.iter().zip([1.0, 2.0, 3.0, 4.0, 5.0]) {
            assert!((got - want / 6.0).abs() < 1e-12);
        }
        let v19 = RandomWalk::nineteen().true_values();
        assert!((v19[9]).abs() < 1e-12);
        assert!((v19[0] + 0.9).abs() < 1e-12);
    }

    #[test]
    fn monte_carlo_average_matches_truth() {
        // Mean return from the middle of the 5-state walk is v(C) = 0.5.
        let mut w = RandomWalk::new(5, 0.0);
        let mut rng = StdRng::seed_from_u64(0);
        let n = 20_000;
        let mut total = 0.0;
        for _ in 0..n {
            w.reset(&mut rng);
            loop {
                let s = w.step(0);
                total += s.reward;
                if s.done() {
                    break;
                }
            }
        }
        assert!((total / f64::from(n) - 0.5).abs() < 0.01);
    }
}
