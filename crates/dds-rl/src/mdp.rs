//! Finite Markov decision processes and dynamic programming.
//!
//! When the model `P(s', r | s, a)` is known, the Bellman equations can be solved
//! directly. [`value_iteration`] applies the optimality operator
//! `V(s) ← maxₐ Σ P(s', r | s, a) [r + γ V(s')]` until it converges;
//! [`policy_iteration`] alternates exact [`policy_evaluation`] with greedy
//! improvement. Both return an optimal policy.

/// One possible result of taking an action: next state `next` with reward
/// `reward`, with probability `prob`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    /// Probability of this outcome.
    pub prob: f64,
    /// Next state.
    pub next: usize,
    /// Reward for the transition.
    pub reward: f64,
}

/// A finite MDP given by its full transition model.
///
/// Terminal states have value 0 and no actions; their outcome lists are ignored.
#[derive(Clone, Debug)]
pub struct FiniteMdp {
    n_states: usize,
    n_actions: usize,
    /// Indexed by `s * n_actions + a`.
    outcomes: Vec<Vec<Outcome>>,
    terminal: Vec<bool>,
}

impl FiniteMdp {
    /// An MDP with no transitions defined yet; fill it with [`set`](Self::set).
    pub fn new(n_states: usize, n_actions: usize) -> Self {
        Self {
            n_states,
            n_actions,
            outcomes: vec![Vec::new(); n_states * n_actions],
            terminal: vec![false; n_states],
        }
    }

    /// Number of states.
    pub fn num_states(&self) -> usize {
        self.n_states
    }

    /// Number of actions.
    pub fn num_actions(&self) -> usize {
        self.n_actions
    }

    /// Define the outcomes of action `a` in state `s`.
    ///
    /// # Panics
    ///
    /// If an index is out of range, a probability is negative, or the
    /// probabilities do not sum to 1.
    pub fn set(&mut self, s: usize, a: usize, outcomes: Vec<Outcome>) {
        assert!(
            s < self.n_states && a < self.n_actions,
            "index out of range"
        );
        assert!(
            outcomes
                .iter()
                .all(|o| o.prob >= 0.0 && o.next < self.n_states),
            "invalid outcome for (s = {s}, a = {a})"
        );
        let total: f64 = outcomes.iter().map(|o| o.prob).sum();
        assert!(
            (total - 1.0).abs() < 1e-9,
            "probabilities for (s = {s}, a = {a}) sum to {total}"
        );
        self.outcomes[s * self.n_actions + a] = outcomes;
    }

    /// Mark `s` as terminal.
    pub fn set_terminal(&mut self, s: usize) {
        self.terminal[s] = true;
    }

    /// Whether `s` is terminal.
    pub fn is_terminal(&self, s: usize) -> bool {
        self.terminal[s]
    }

    /// Outcomes of action `a` in state `s`.
    pub fn outcomes(&self, s: usize, a: usize) -> &[Outcome] {
        &self.outcomes[s * self.n_actions + a]
    }

    /// One-step lookahead `Q(s, a) = Σ P(s', r | s, a) [r + γ V(s')]`.
    pub fn q_value(&self, values: &[f64], gamma: f64, s: usize, a: usize) -> f64 {
        self.outcomes(s, a)
            .iter()
            .map(|o| o.prob * (o.reward + gamma * values[o.next]))
            .sum()
    }

    /// The greedy action in `s` with respect to `values` and its Q-value.
    /// Ties go to the lowest action index. Returns `(0, 0.0)` for terminal states.
    pub fn greedy(&self, values: &[f64], gamma: f64, s: usize) -> (usize, f64) {
        if self.terminal[s] {
            return (0, 0.0);
        }
        (0..self.n_actions)
            .map(|a| (a, self.q_value(values, gamma, s, a)))
            .fold((0, f64::NEG_INFINITY), |best, cur| {
                if cur.1 > best.1 + 1e-12 { cur } else { best }
            })
    }
}

/// Result of a dynamic-programming solve.
#[derive(Clone, Debug)]
pub struct DpSolution {
    /// Optimal state values `V*(s)`.
    pub values: Vec<f64>,
    /// A greedy (optimal) action per state; arbitrary (0) for terminal states.
    pub policy: Vec<usize>,
    /// Sweeps (value iteration) or improvement steps (policy iteration).
    pub iterations: usize,
    /// Per iteration: largest value change (value iteration) or number of
    /// states whose action changed (policy iteration).
    pub history: Vec<f64>,
}

/// Value iteration: sweep the Bellman optimality backup until the largest change
/// in a sweep falls below `tol`, or `max_iter` sweeps.
///
/// Updates in place (Gauss–Seidel), which converges at least as fast as the
/// two-array (Jacobi) form.
///
/// # Panics
///
/// If `gamma` is outside `[0, 1]`.
pub fn value_iteration(mdp: &FiniteMdp, gamma: f64, tol: f64, max_iter: usize) -> DpSolution {
    assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
    let mut values = vec![0.0; mdp.num_states()];
    let mut history = Vec::new();
    for _ in 0..max_iter {
        let mut delta: f64 = 0.0;
        for s in 0..mdp.num_states() {
            if mdp.is_terminal(s) {
                continue;
            }
            let (_, best) = mdp.greedy(&values, gamma, s);
            delta = delta.max((best - values[s]).abs());
            values[s] = best;
        }
        history.push(delta);
        if delta < tol {
            break;
        }
    }
    let policy = (0..mdp.num_states())
        .map(|s| mdp.greedy(&values, gamma, s).0)
        .collect();
    DpSolution {
        values,
        policy,
        iterations: history.len(),
        history,
    }
}

/// Iterative policy evaluation: `V^π` for the deterministic `policy`, to within
/// `tol` (largest change in a sweep), or after `max_iter` sweeps.
///
/// # Panics
///
/// If `policy` has the wrong length or `gamma` is outside `[0, 1]`.
pub fn policy_evaluation(
    mdp: &FiniteMdp,
    policy: &[usize],
    gamma: f64,
    tol: f64,
    max_iter: usize,
) -> Vec<f64> {
    assert_eq!(policy.len(), mdp.num_states(), "one action per state");
    assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
    let mut values = vec![0.0; mdp.num_states()];
    for _ in 0..max_iter {
        let mut delta: f64 = 0.0;
        for s in 0..mdp.num_states() {
            if mdp.is_terminal(s) {
                continue;
            }
            let v = mdp.q_value(&values, gamma, s, policy[s]);
            delta = delta.max((v - values[s]).abs());
            values[s] = v;
        }
        if delta < tol {
            break;
        }
    }
    values
}

/// Policy iteration: evaluate the current policy, act greedily on its values,
/// and repeat until the policy stops changing (or `max_iter` improvements).
///
/// Starts from the all-zeros policy. With `gamma = 1`, that policy must reach a
/// terminal state with probability 1, or its evaluation will not converge;
/// `max_iter` then caps each evaluation at `max_iter` sweeps.
pub fn policy_iteration(mdp: &FiniteMdp, gamma: f64, tol: f64, max_iter: usize) -> DpSolution {
    let mut policy = vec![0; mdp.num_states()];
    let mut values = vec![0.0; mdp.num_states()];
    let mut history = Vec::new();
    for _ in 0..max_iter {
        values = policy_evaluation(mdp, &policy, gamma, tol, max_iter);
        let mut changed = 0usize;
        for (s, action) in policy.iter_mut().enumerate() {
            let (best, best_q) = mdp.greedy(&values, gamma, s);
            // Only switch on a strict improvement, so ties cannot cycle.
            if best != *action && best_q > mdp.q_value(&values, gamma, s, *action) + tol {
                *action = best;
                changed += 1;
            }
        }
        history.push(changed as f64);
        if changed == 0 {
            break;
        }
    }
    DpSolution {
        values,
        policy,
        iterations: history.len(),
        history,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two states: from 0, action 0 stays (+0), action 1 goes to terminal 1 (+1).
    fn chain() -> FiniteMdp {
        let mut m = FiniteMdp::new(2, 2);
        m.set(
            0,
            0,
            vec![Outcome {
                prob: 1.0,
                next: 0,
                reward: 0.0,
            }],
        );
        m.set(
            0,
            1,
            vec![Outcome {
                prob: 1.0,
                next: 1,
                reward: 1.0,
            }],
        );
        m.set_terminal(1);
        m
    }

    #[test]
    fn chain_is_solved_exactly() {
        let sol = value_iteration(&chain(), 0.9, 1e-12, 1000);
        assert_eq!(sol.policy[0], 1);
        assert!((sol.values[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn evaluating_a_self_loop_with_reward() {
        // V = 2 + 0.5 V  ⇒  V = 4.
        let mut m = FiniteMdp::new(1, 1);
        m.set(
            0,
            0,
            vec![Outcome {
                prob: 1.0,
                next: 0,
                reward: 2.0,
            }],
        );
        let v = policy_evaluation(&m, &[0], 0.5, 1e-12, 10_000);
        assert!((v[0] - 4.0).abs() < 1e-9);
    }

    #[test]
    #[should_panic(expected = "sum to")]
    fn rejects_bad_probabilities() {
        let mut m = FiniteMdp::new(2, 1);
        m.set(
            0,
            0,
            vec![Outcome {
                prob: 0.5,
                next: 1,
                reward: 0.0,
            }],
        );
    }
}
