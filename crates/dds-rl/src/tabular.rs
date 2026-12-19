//! Model-free tabular control: Monte Carlo, SARSA (one-step, n-step and λ) and
//! Q-learning.
//!
//! All of them learn an action-value table `Q(s, a)` from sampled episodes while
//! acting ε-greedily. They differ in the target each update moves toward:
//!
//! | Method | Target for `Q(sₜ, aₜ)` | Policy learned |
//! |---|---|---|
//! | Monte Carlo | the full return `Gₜ` | on-policy (ε-greedy) |
//! | SARSA | `rₜ₊₁ + γ Q(sₜ₊₁, aₜ₊₁)` | on-policy (ε-greedy) |
//! | Q-learning | `rₜ₊₁ + γ maxₐ Q(sₜ₊₁, a)` | off-policy (greedy) |
//! | n-step SARSA | `n` rewards, then `γⁿ Q(sₜ₊ₙ, aₜ₊ₙ)` | on-policy (ε-greedy) |
//! | SARSA(λ) | the λ-return, via eligibility traces | on-policy (ε-greedy) |
//!
//! Monte Carlo waits for the episode to end; SARSA and Q-learning bootstrap from
//! the current estimate after every step (temporal-difference learning). The
//! multi-step methods sit in between.

use rand::{Rng, RngExt};

use crate::env::{DiscreteActions, DiscreteStates};
use crate::td::Trace;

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

/// With probability `epsilon` a uniformly random action, otherwise a greedy one,
/// breaking ties at random.
///
/// Random tie-breaking matters with sparse rewards: while every `Q` is still
/// equal, a fixed tie rule (always action 0) turns "greedy" into "always push the
/// same way", and the agent may never find the reward.
#[expect(
    clippy::float_cmp,
    reason = "a tie means bit-identical values, e.g. all still at q_init"
)]
pub fn epsilon_greedy<R: Rng + ?Sized>(q: &QTable, s: usize, epsilon: f64, rng: &mut R) -> usize {
    if rng.random_bool(epsilon) {
        return rng.random_range(0..q.num_actions());
    }
    let row = q.row(s);
    let best = q.max(s);
    let ties = row.iter().filter(|&&v| v == best).count();
    if ties == 1 {
        return q.greedy(s);
    }
    let pick = rng.random_range(0..ties);
    row.iter()
        .enumerate()
        .filter(|&(_, &v)| v == best)
        .nth(pick)
        .map_or(0, |(a, _)| a)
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
    /// Number of steps in each training episode.
    pub lengths: Vec<usize>,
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
    let mut lengths = Vec::with_capacity(cfg.episodes);
    for _ in 0..cfg.episodes {
        env.reset(rng);
        let mut s = env.state();
        let mut a = epsilon_greedy(&q, s, cfg.epsilon, rng);
        let mut total = 0.0;
        let mut steps = 0;
        loop {
            let step = env.step(a);
            total += step.reward;
            steps += 1;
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
        lengths.push(steps);
    }
    Training {
        q,
        returns,
        lengths,
    }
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

/// n-step SARSA (S&B §7.2): like SARSA, but the target uses `n` rewards before
/// bootstrapping, `G = r₁ + … + γⁿ⁻¹ rₙ + γⁿ Q(sₙ, aₙ)`. Credit for a reward
/// reaches the `n` preceding state–action pairs at once instead of one per
/// episode.
///
/// # Panics
///
/// If `n` is zero.
pub fn n_step_sarsa<E, R>(env: &mut E, cfg: &TabularConfig, n: usize, rng: &mut R) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    assert!(n > 0, "n must be at least 1");
    let mut q = QTable::new(env.num_states(), env.num_actions(), cfg.q_init);
    let mut returns = Vec::with_capacity(cfg.episodes);
    let mut lengths = Vec::with_capacity(cfg.episodes);
    for _ in 0..cfg.episodes {
        env.reset(rng);
        let mut states = vec![env.state()];
        let mut actions = vec![epsilon_greedy(&q, states[0], cfg.epsilon, rng)];
        let mut rewards: Vec<f64> = Vec::new();
        let mut end: Option<(usize, bool)> = None; // (T, terminated)
        let mut t = 0;
        loop {
            if end.is_none() {
                let step = env.step(actions[t]);
                let s2 = env.state();
                states.push(s2);
                rewards.push(step.reward);
                // Draw the next action even at a terminal state (it is then unused),
                // so the random stream matches one-step SARSA exactly for n = 1.
                actions.push(epsilon_greedy(&q, s2, cfg.epsilon, rng));
                if step.done() {
                    end = Some((t + 1, step.terminated));
                }
            }
            if let Some(tau) = (t + 1).checked_sub(n) {
                let horizon = end.map_or(tau + n, |(big_t, _)| (tau + n).min(big_t));
                let mut g = 0.0;
                let mut discount = 1.0;
                for r in &rewards[tau..horizon] {
                    g += discount * r;
                    discount *= cfg.gamma;
                }
                let reached_terminal = matches!(end, Some((big_t, true)) if horizon == big_t);
                if !reached_terminal {
                    g += discount * q.get(states[horizon], actions[horizon]);
                }
                let entry = q.get_mut(states[tau], actions[tau]);
                *entry += cfg.alpha * (g - *entry);
                if end.is_some_and(|(big_t, _)| tau + 1 == big_t) {
                    break;
                }
            }
            t += 1;
        }
        returns.push(rewards.iter().sum());
        lengths.push(rewards.len());
    }
    Training {
        q,
        returns,
        lengths,
    }
}

/// SARSA(λ) with eligibility traces over state–action pairs (S&B §12.7): each
/// TD error `δ = r + γ Q(s', a') − Q(s, a)` updates every recently taken pair in
/// proportion to its trace, which decays by `γλ` per step.
pub fn sarsa_lambda<E, R>(
    env: &mut E,
    cfg: &TabularConfig,
    lambda: f64,
    trace: Trace,
    rng: &mut R,
) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let mut q = QTable::new(env.num_states(), env.num_actions(), cfg.q_init);
    let mut z = vec![0.0; q.values.len()];
    let n_a = q.n_actions;
    let mut returns = Vec::with_capacity(cfg.episodes);
    let mut lengths = Vec::with_capacity(cfg.episodes);
    for _ in 0..cfg.episodes {
        z.fill(0.0);
        env.reset(rng);
        let mut s = env.state();
        let mut a = epsilon_greedy(&q, s, cfg.epsilon, rng);
        let mut total = 0.0;
        let mut steps = 0;
        loop {
            let step = env.step(a);
            total += step.reward;
            steps += 1;
            let s2 = env.state();
            let a2 = epsilon_greedy(&q, s2, cfg.epsilon, rng);
            let bootstrap = if step.terminated { 0.0 } else { q.get(s2, a2) };
            let delta = step.reward + cfg.gamma * bootstrap - q.get(s, a);
            match trace {
                Trace::Accumulating => z[s * n_a + a] += 1.0,
                Trace::Replacing => z[s * n_a + a] = 1.0,
            }
            for (qi, zi) in q.values.iter_mut().zip(&mut z) {
                *qi += cfg.alpha * delta * *zi;
                *zi *= cfg.gamma * lambda;
            }
            if step.done() {
                break;
            }
            (s, a) = (s2, a2);
        }
        returns.push(total);
        lengths.push(steps);
    }
    Training {
        q,
        returns,
        lengths,
    }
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
    let mut lengths = Vec::with_capacity(cfg.episodes);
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
        lengths.push(episode.len());
    }
    Training {
        q,
        returns,
        lengths,
    }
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

    /// Total steps over the first 30 episodes on the sparse-reward maze, summed
    /// over 20 runs: smaller means the goal reward propagated faster.
    fn early_steps(
        learn: impl Fn(&mut GridWorld, &TabularConfig, &mut StdRng) -> Training,
    ) -> usize {
        let cfg = TabularConfig {
            episodes: 30,
            alpha: 0.4,
            gamma: 0.95,
            ..TabularConfig::default()
        };
        (0..20)
            .map(|seed| {
                let mut rng = StdRng::seed_from_u64(seed);
                learn(&mut GridWorld::dyna_maze(), &cfg, &mut rng)
                    .lengths
                    .iter()
                    .sum::<usize>()
            })
            .sum()
    }

    #[test]
    fn multi_step_methods_learn_the_maze_faster() {
        let one = early_steps(sarsa);
        let n8 = early_steps(|e, c, r| n_step_sarsa(e, c, 8, r));
        let lam = early_steps(|e, c, r| sarsa_lambda(e, c, 0.9, Trace::Replacing, r));
        assert!(
            n8 < one && lam < one,
            "SARSA {one}, 8-step {n8}, SARSA(0.9) {lam}"
        );
    }

    #[test]
    fn n_step_sarsa_with_n_1_is_sarsa() {
        let cfg = TabularConfig::default();
        let a = sarsa(
            &mut GridWorld::cliff_walking(),
            &cfg,
            &mut StdRng::seed_from_u64(5),
        );
        let b = n_step_sarsa(
            &mut GridWorld::cliff_walking(),
            &cfg,
            1,
            &mut StdRng::seed_from_u64(5),
        );
        assert_eq!(a.q, b.q);
        assert_eq!(a.returns, b.returns);
    }

    #[test]
    fn sarsa_lambda_with_lambda_0_is_sarsa() {
        let cfg = TabularConfig::default();
        let a = sarsa(
            &mut GridWorld::cliff_walking(),
            &cfg,
            &mut StdRng::seed_from_u64(6),
        );
        let b = sarsa_lambda(
            &mut GridWorld::cliff_walking(),
            &cfg,
            0.0,
            Trace::Accumulating,
            &mut StdRng::seed_from_u64(6),
        );
        assert_eq!(a.returns, b.returns);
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
