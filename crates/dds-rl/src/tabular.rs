//! Model-free tabular control: Monte Carlo, SARSA and Q-learning.
//!
//! All three learn an action-value table `Q(s, a)` from sampled episodes while
//! acting ε-greedily. They differ in the target each update moves toward:
//!
//! | Method | Target for `Q(sₜ, aₜ)` | Policy learned |
//! |---|---|---|
//! | Monte Carlo | the full return `Gₜ` | on-policy (ε-greedy) |
//! | SARSA | `rₜ₊₁ + γ Q(sₜ₊₁, aₜ₊₁)` | on-policy (ε-greedy) |
//! | Q-learning | `rₜ₊₁ + γ maxₐ Q(sₜ₊₁, a)` | off-policy (greedy) |
//!
//! Monte Carlo waits for the episode to end; SARSA and Q-learning bootstrap from
//! the current estimate after every step (temporal-difference learning).

use rand::{Rng, RngExt};

use crate::env::{DiscreteActions, DiscreteStates};

/// An action-value table `Q(s, a)`.
#[derive(Clone, Debug, PartialEq)]
pub struct QTable {
    n_actions: usize,
    values: Vec<f64>,
}

impl QTable {
    /// A table for `n_states × n_actions`, every entry set to `init`.
    ///
    /// Optimistic `init` (above any achievable return) encourages exploration.
    pub fn new(n_states: usize, n_actions: usize, init: f64) -> Self {
        Self {
            n_actions,
            values: vec![init; n_states * n_actions],
        }
    }

    /// Number of states.
    pub fn num_states(&self) -> usize {
        self.values.len() / self.n_actions
    }

    /// Number of actions.
    pub fn num_actions(&self) -> usize {
        self.n_actions
    }

    /// `Q(s, a)`.
    pub fn get(&self, s: usize, a: usize) -> f64 {
        self.values[s * self.n_actions + a]
    }

    /// Mutable `Q(s, a)`.
    pub fn get_mut(&mut self, s: usize, a: usize) -> &mut f64 {
        &mut self.values[s * self.n_actions + a]
    }

    /// `Q(s, ·)`.
    pub fn row(&self, s: usize) -> &[f64] {
        &self.values[s * self.n_actions..(s + 1) * self.n_actions]
    }

    /// The greedy action in `s`; ties go to the lowest index.
    pub fn greedy(&self, s: usize) -> usize {
        let row = self.row(s);
        (1..row.len()).fold(0, |best, a| if row[a] > row[best] { a } else { best })
    }

    /// `maxₐ Q(s, a)`.
    pub fn max(&self, s: usize) -> f64 {
        self.row(s)
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// The greedy policy, one action per state.
    pub fn greedy_policy(&self) -> Vec<usize> {
        (0..self.num_states()).map(|s| self.greedy(s)).collect()
    }

    /// The state values of the greedy policy, `V(s) = maxₐ Q(s, a)`.
    pub fn state_values(&self) -> Vec<f64> {
        (0..self.num_states()).map(|s| self.max(s)).collect()
    }
}

/// With probability `epsilon` a uniformly random action, otherwise the greedy one.
pub fn epsilon_greedy<R: Rng + ?Sized>(q: &QTable, s: usize, epsilon: f64, rng: &mut R) -> usize {
    if rng.random_bool(epsilon) {
        rng.random_range(0..q.num_actions())
    } else {
        q.greedy(s)
    }
}

/// Settings shared by the tabular learners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TabularConfig {
    /// Number of training episodes.
    pub episodes: usize,
    /// Step size `α`.
    pub alpha: f64,
    /// Discount `γ`.
    pub gamma: f64,
    /// Exploration rate, held constant.
    pub epsilon: f64,
    /// Initial value of every `Q(s, a)`.
    pub q_init: f64,
}

impl Default for TabularConfig {
    fn default() -> Self {
        Self {
            episodes: 500,
            alpha: 0.1,
            gamma: 1.0,
            epsilon: 0.1,
            q_init: 0.0,
        }
    }
}

/// What a tabular learner returns.
#[derive(Clone, Debug)]
pub struct Training {
    /// The learned action values.
    pub q: QTable,
    /// Undiscounted return of each training episode (collected while exploring).
    pub returns: Vec<f64>,
}

/// The step-wise temporal-difference target, which is all that separates SARSA
/// from Q-learning.
#[derive(Clone, Copy)]
enum TdTarget {
    Sarsa,
    QLearning,
}

fn td_control<E, R>(env: &mut E, cfg: &TabularConfig, rng: &mut R, kind: TdTarget) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let mut q = QTable::new(env.num_states(), env.num_actions(), cfg.q_init);
    let mut returns = Vec::with_capacity(cfg.episodes);
    for _ in 0..cfg.episodes {
        env.reset(rng);
        let mut s = env.state();
        let mut a = epsilon_greedy(&q, s, cfg.epsilon, rng);
        let mut total = 0.0;
        loop {
            let step = env.step(a);
            total += step.reward;
            let s2 = env.state();
            let a2 = epsilon_greedy(&q, s2, cfg.epsilon, rng);
            let bootstrap = if step.terminated {
                0.0
            } else {
                match kind {
                    TdTarget::Sarsa => q.get(s2, a2),
                    TdTarget::QLearning => q.max(s2),
                }
            };
            let target = step.reward + cfg.gamma * bootstrap;
            let entry = q.get_mut(s, a);
            *entry += cfg.alpha * (target - *entry);
            if step.done() {
                break;
            }
            (s, a) = (s2, a2);
        }
        returns.push(total);
    }
    Training { q, returns }
}

/// SARSA (on-policy TD control): `Q(s, a) += α [r + γ Q(s', a') − Q(s, a)]`, where
/// `a'` is the action the ε-greedy policy actually takes next.
pub fn sarsa<E, R>(env: &mut E, cfg: &TabularConfig, rng: &mut R) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    td_control(env, cfg, rng, TdTarget::Sarsa)
}

/// Q-learning (off-policy TD control): `Q(s, a) += α [r + γ maxₐ' Q(s', a') − Q(s, a)]`.
/// Learns the greedy policy's values while behaving ε-greedily.
pub fn q_learning<E, R>(env: &mut E, cfg: &TabularConfig, rng: &mut R) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    td_control(env, cfg, rng, TdTarget::QLearning)
}

/// Every-visit, constant-α Monte Carlo control: after each episode, move
/// `Q(sₜ, aₜ)` toward the observed return `Gₜ` for every step `t`.
///
/// Episodes must end (by termination or truncation) for any update to happen.
pub fn monte_carlo_control<E, R>(env: &mut E, cfg: &TabularConfig, rng: &mut R) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let mut q = QTable::new(env.num_states(), env.num_actions(), cfg.q_init);
    let mut returns = Vec::with_capacity(cfg.episodes);
    let mut episode: Vec<(usize, usize, f64)> = Vec::new();
    for _ in 0..cfg.episodes {
        episode.clear();
        env.reset(rng);
        loop {
            let s = env.state();
            let a = epsilon_greedy(&q, s, cfg.epsilon, rng);
            let step = env.step(a);
            episode.push((s, a, step.reward));
            if step.done() {
                break;
            }
        }
        // Accumulate returns backward: Gₜ = rₜ₊₁ + γ Gₜ₊₁.
        let mut g = 0.0;
        for &(s, a, r) in episode.iter().rev() {
            g = r + cfg.gamma * g;
            let entry = q.get_mut(s, a);
            *entry += cfg.alpha * (g - *entry);
        }
        returns.push(episode.iter().map(|&(_, _, r)| r).sum());
    }
    Training { q, returns }
}

/// Follow a deterministic `policy` for one episode; returns the visited states
/// (starting state included) and the undiscounted return.
pub fn rollout<E, R>(env: &mut E, policy: &[usize], rng: &mut R) -> (Vec<usize>, f64)
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    env.reset(rng);
    let mut states = vec![env.state()];
    let mut total = 0.0;
    loop {
        let step = env.step(policy[env.state()]);
        total += step.reward;
        states.push(env.state());
        if step.done() {
            return (states, total);
        }
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::gridworld::GridWorld;
    use crate::mdp::value_iteration;

    #[test]
    fn q_learning_finds_the_cliff_edge_path() {
        let mut env = GridWorld::cliff_walking();
        let mut rng = StdRng::seed_from_u64(0);
        let t = q_learning(&mut env, &TabularConfig::default(), &mut rng);
        let (states, ret) = rollout(&mut env, &t.q.greedy_policy(), &mut rng);
        // Optimal: up, 11 × right, down = 13 steps, return −13.
        assert_eq!(states.len() - 1, 13);
        assert!((ret + 13.0).abs() < 1e-12);
    }

    #[test]
    fn sarsa_earns_more_than_q_learning_while_exploring() {
        // Sutton & Barto, Fig. 6.4: SARSA learns the safe path, so its online
        // (ε-greedy) returns beat Q-learning's, which keeps falling off the cliff.
        let cfg = TabularConfig::default();
        let mean_after = |t: &Training| t.returns[100..].iter().sum::<f64>() / 400.0;
        let mut rng = StdRng::seed_from_u64(1);
        let s = sarsa(&mut GridWorld::cliff_walking(), &cfg, &mut rng);
        let q = q_learning(&mut GridWorld::cliff_walking(), &cfg, &mut rng);
        assert!(
            mean_after(&s) > mean_after(&q) + 10.0,
            "SARSA {:.1} vs Q-learning {:.1}",
            mean_after(&s),
            mean_after(&q)
        );
    }

    #[test]
    fn monte_carlo_matches_dp_policy_on_deterministic_world() {
        let mut env = GridWorld::russell_norvig();
        env.slip = 0.0;
        let opt = value_iteration(&env.to_mdp(), 1.0, 1e-12, 1000);
        let cfg = TabularConfig {
            episodes: 3000,
            epsilon: 0.2,
            alpha: 0.05,
            ..TabularConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(2);
        let t = monte_carlo_control(&mut env, &cfg, &mut rng);
        let (_, ret) = rollout(&mut env, &t.q.greedy_policy(), &mut rng);
        let (_, best) = rollout(&mut env, &opt.policy, &mut rng);
        assert!((ret - best).abs() < 1e-9, "MC return {ret}, optimal {best}");
    }

    #[test]
    fn greedy_breaks_ties_low() {
        let mut q = QTable::new(1, 3, 0.0);
        assert_eq!(q.greedy(0), 0);
        *q.get_mut(0, 2) = 1.0;
        assert_eq!(q.greedy(0), 2);
        assert!((q.max(0) - 1.0).abs() < 1e-12);
    }
}
