//! Multi-step temporal-difference prediction: n-step TD, the λ-return and
//! TD(λ) with eligibility traces.
//!
//! One-step TD bootstraps after a single reward; Monte Carlo waits for the whole
//! return. Both extremes are rarely best. **n-step TD** uses `n` rewards and then
//! bootstraps,
//!
//! ```text
//! G_{t:t+n} = r_{t+1} + γ r_{t+2} + … + γⁿ⁻¹ r_{t+n} + γⁿ V(s_{t+n}).
//! ```
//!
//! The **λ-return** averages all of them with weights `(1 − λ) λⁿ⁻¹`, so `λ = 0`
//! is one-step TD and `λ = 1` is Monte Carlo. Computing it needs the future
//! (the *forward view*); **TD(λ)** gets the same effect online with an
//! *eligibility trace* `z(s)` that remembers recently visited states and sends
//! each TD error `δₜ` back to them (the *backward view*). With updates deferred
//! to the end of the episode the two views are exactly equal.
//!
//! Each function runs **one episode** and updates `values` (indexed by
//! [`DiscreteStates::state`]); terminal states must keep value 0.

use rand::Rng;

use crate::env::{DiscreteActions, DiscreteStates};

/// One recorded episode: states `s₀ … s_T`, rewards `r₁ … r_T`, and whether
/// `s_T` is terminal (as opposed to cut off by a time limit).
struct Episode {
    states: Vec<usize>,
    rewards: Vec<f64>,
    terminated: bool,
}

fn record<E, R>(env: &mut E, policy: &mut impl FnMut(usize) -> usize, rng: &mut R) -> Episode
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    env.reset(rng);
    let mut states = vec![env.state()];
    let mut rewards = Vec::new();
    loop {
        let step = env.step(policy(env.state()));
        states.push(env.state());
        rewards.push(step.reward);
        if step.done() {
            return Episode {
                states,
                rewards,
                terminated: step.terminated,
            };
        }
    }
}

/// n-step TD prediction for one episode (S&B §7.1), updating online:
/// `V(sₜ) += α [G_{t:t+n} − V(sₜ)]` as soon as `G_{t:t+n}` is available.
/// `n = 1` is TD(0); `n` ≥ episode length is constant-α Monte Carlo.
///
/// # Panics
///
/// If `n` is zero.
pub fn n_step_td<E, R>(
    env: &mut E,
    values: &mut [f64],
    mut policy: impl FnMut(usize) -> usize,
    n: usize,
    alpha: f64,
    gamma: f64,
    rng: &mut R,
) where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    assert!(n > 0, "n must be at least 1");
    env.reset(rng);
    let mut states = vec![env.state()];
    let mut rewards: Vec<f64> = Vec::new();
    let mut end: Option<(usize, bool)> = None; // (T, terminated)
    let mut t = 0;
    loop {
        if end.is_none() {
            let step = env.step(policy(env.state()));
            states.push(env.state());
            rewards.push(step.reward);
            if step.done() {
                end = Some((t + 1, step.terminated));
            }
        }
        // τ is the step whose estimate is updated now.
        if let Some(tau) = (t + 1).checked_sub(n) {
            let horizon = end.map_or(tau + n, |(big_t, _)| (tau + n).min(big_t));
            let mut g = 0.0;
            let mut discount = 1.0;
            for r in &rewards[tau..horizon] {
                g += discount * r;
                discount *= gamma;
            }
            // Bootstrap unless the n-step window reached a true terminal.
            let reached_terminal = matches!(end, Some((big_t, true)) if horizon == big_t);
            if !reached_terminal {
                g += discount * values[states[horizon]];
            }
            let s = states[tau];
            values[s] += alpha * (g - values[s]);
            if end.is_some_and(|(big_t, _)| tau + 1 == big_t) {
                return;
            }
        }
        t += 1;
    }
}

/// λ-returns `G^λₜ` for every step of a recorded episode, from `values`, by the
/// O(T) backward recursion
/// `G^λₜ = rₜ₊₁ + γ [(1 − λ) V(sₜ₊₁) + λ G^λₜ₊₁]`, with `G^λ_{T−1} = r_T + γ V(s_T)`
/// and `V(s_T) = 0` at a true terminal.
fn lambda_returns(ep: &Episode, values: &[f64], lambda: f64, gamma: f64) -> Vec<f64> {
    let big_t = ep.rewards.len();
    let tail = if ep.terminated {
        0.0
    } else {
        values[ep.states[big_t]]
    };
    let mut g = vec![0.0; big_t];
    let mut next = tail;
    for t in (0..big_t).rev() {
        let v_next = if t + 1 == big_t {
            tail
        } else {
            values[ep.states[t + 1]]
        };
        g[t] = ep.rewards[t] + gamma * ((1.0 - lambda) * v_next + lambda * next);
        next = g[t];
    }
    g
}

/// The offline λ-return algorithm for one episode (S&B §12.1): nothing changes
/// during the episode; at the end, for `t = 0, 1, …`, `V(sₜ) += α [G^λₜ − V(sₜ)]`,
/// with the λ-returns computed from the values before the episode and each update
/// applied in turn.
///
/// Applying the updates in turn (rather than summing increments that all use the
/// old `V(sₜ)`) keeps a state visited `k` times from taking an effective step of
/// `kα`. The summed form is the one that equals offline TD(λ) exactly; see
/// [`td_lambda`].
pub fn lambda_return_offline<E, R>(
    env: &mut E,
    values: &mut [f64],
    mut policy: impl FnMut(usize) -> usize,
    lambda: f64,
    alpha: f64,
    gamma: f64,
    rng: &mut R,
) where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let ep = record(env, &mut policy, rng);
    let g = lambda_returns(&ep, values, lambda, gamma);
    for (&s, gt) in ep.states.iter().zip(g) {
        values[s] += alpha * (gt - values[s]);
    }
}

/// How an eligibility trace responds to a visit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trace {
    /// `z(s) += 1`: repeated visits add up (the classic TD(λ)).
    Accumulating,
    /// `z(s) = 1`: a revisit resets the trace instead of growing it.
    Replacing,
}

/// TD(λ) with eligibility traces for one episode (S&B §12.2): after each step,
/// `δ = r + γ V(s') − V(s)`, mark `s` in the trace, `V += α δ z`, then decay
/// `z ← γλ z`.
///
/// With `online = false` the increments are summed with the values held fixed
/// and applied at the end. With accumulating traces this equals, exactly, the
/// summed λ-return update `Σₜ α [G^λₜ − V(sₜ)]` (the forward and backward views
/// coincide); [`lambda_return_offline`] applies those updates one at a time.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the algorithm's parameters"
)]
pub fn td_lambda<E, R>(
    env: &mut E,
    values: &mut [f64],
    mut policy: impl FnMut(usize) -> usize,
    lambda: f64,
    alpha: f64,
    gamma: f64,
    trace: Trace,
    online: bool,
    rng: &mut R,
) where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let mut z = vec![0.0; values.len()];
    let mut pending = vec![0.0; values.len()];
    env.reset(rng);
    loop {
        let s = env.state();
        let step = env.step(policy(s));
        let s2 = env.state();
        let v_next = if step.terminated { 0.0 } else { values[s2] };
        let delta = step.reward + gamma * v_next - values[s];
        match trace {
            Trace::Accumulating => z[s] += 1.0,
            Trace::Replacing => z[s] = 1.0,
        }
        let target = if online { &mut *values } else { &mut pending };
        for (v, zi) in target.iter_mut().zip(&mut z) {
            *v += alpha * delta * *zi;
            *zi *= gamma * lambda;
        }
        if step.done() {
            break;
        }
    }
    if !online {
        for (v, p) in values.iter_mut().zip(pending) {
            *v += p;
        }
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::*;
    use crate::random_walk::RandomWalk;

    /// Mean RMS error over `episodes` episodes and `runs` runs (S&B's measure).
    fn mean_rms(
        runs: u64,
        episodes: usize,
        mut learn: impl FnMut(&mut RandomWalk, &mut [f64], &mut StdRng),
    ) -> f64 {
        let mut total = 0.0;
        for run in 0..runs {
            let mut env = RandomWalk::nineteen();
            let mut v = vec![0.0; 21];
            let mut rng = StdRng::seed_from_u64(run);
            for _ in 0..episodes {
                learn(&mut env, &mut v, &mut rng);
                total += env.rms_error(&v);
            }
        }
        total / (runs as f64 * episodes as f64)
    }

    #[test]
    fn offline_td_lambda_equals_summed_lambda_return() {
        // Forward view: record an episode, then sum α (G^λₜ − V(sₜ)) with V fixed.
        // Backward view: offline TD(λ) with accumulating traces on the same episode.
        for lambda in [0.0, 0.5, 0.9, 1.0] {
            let mut env = RandomWalk::nineteen();
            let mut v: Vec<f64> = (0..21).map(|i| 0.01 * f64::from(i % 7)).collect();
            v[19] = 0.0;
            v[20] = 0.0;
            for ep_seed in 0..20 {
                let (alpha, gamma) = (0.1, 0.9);
                let ep = record(&mut env, &mut |_| 0, &mut StdRng::seed_from_u64(ep_seed));
                let g = lambda_returns(&ep, &v, lambda, gamma);
                let mut forward = v.clone();
                for (&s, gt) in ep.states.iter().zip(&g) {
                    forward[s] += alpha * (gt - v[s]);
                }
                let mut backward = v.clone();
                td_lambda(
                    &mut env,
                    &mut backward,
                    |_| 0,
                    lambda,
                    alpha,
                    gamma,
                    Trace::Accumulating,
                    false,
                    &mut StdRng::seed_from_u64(ep_seed),
                );
                for (a, b) in forward.iter().zip(&backward) {
                    assert!((a - b).abs() < 1e-12, "λ = {lambda}: {a} vs {b}");
                }
                v = backward;
            }
        }
    }

    #[test]
    fn n_step_with_long_window_converges_like_monte_carlo() {
        // With n beyond any episode length every target is the full return
        // (constant-α Monte Carlo); with a small α it settles near v.
        let mut env = RandomWalk::nineteen();
        let mut v = vec![0.0; 21];
        let mut rng = StdRng::seed_from_u64(0);
        for _ in 0..500 {
            n_step_td(&mut env, &mut v, |_| 0, 10_000, 0.01, 1.0, &mut rng);
        }
        let err = env.rms_error(&v);
        assert!(err < 0.1, "final error {err:.3}");
    }

    #[test]
    fn intermediate_n_beats_both_extremes() {
        // S&B Fig. 7.2: over the first 10 episodes, n = 4 beats n = 1 and n = 512
        // at their own best step sizes from a small grid.
        let best = |n: usize| {
            [0.1, 0.2, 0.4, 0.6, 0.8]
                .into_iter()
                .map(|alpha| {
                    mean_rms(50, 10, |env, v, rng| {
                        n_step_td(env, v, |_| 0, n, alpha, 1.0, rng);
                    })
                })
                .fold(f64::INFINITY, f64::min)
        };
        let (one, four, many) = (best(1), best(4), best(512));
        assert!(
            four < one && four < many,
            "n=1 {one:.3}, n=4 {four:.3}, n=512 {many:.3}"
        );
    }

    #[test]
    fn td_lambda_learns_true_values() {
        let err = mean_rms(10, 1, |env, v, rng| {
            for _ in 0..300 {
                td_lambda(
                    env,
                    v,
                    |_| 0,
                    0.8,
                    0.02,
                    1.0,
                    Trace::Accumulating,
                    true,
                    rng,
                );
            }
        });
        assert!(err < 0.1, "TD(0.8) error after 300 episodes {err:.3}");
    }
}
