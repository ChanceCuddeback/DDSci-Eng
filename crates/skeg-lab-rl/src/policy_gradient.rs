//! Policy gradient methods with a linear-softmax policy.
//!
//! Instead of learning values and acting greedily on them, optimize the policy
//! `π_θ(a | s)` directly by gradient ascent on the expected return `J(θ)`. The
//! policy gradient theorem gives
//!
//! ```text
//! ∇J(θ) = E[ Σₜ γᵗ (Gₜ − b(sₜ)) ∇ ln π_θ(aₜ | sₜ) ],
//! ```
//!
//! where `Gₜ` is the return from step `t` and `b` is any baseline that does not
//! depend on the action; a good baseline (≈ the state value) leaves the gradient
//! unbiased but cuts its variance. [`reinforce`] estimates this from whole
//! episodes (Williams, 1992).
//!
//! The policy here is a softmax over linear action preferences
//! `h(s, a) = θ · x(s, a)`, whose score function has the closed form
//! `∇ ln π(a | s) = x(s, a) − Σ_b π(b | s) x(s, b)`. Deep versions replace `h` with
//! a neural network and let autodiff compute the score (see the chapter examples).

use std::fmt;

use rand::{Rng, RngExt};

use crate::env::DiscreteActions;

/// Feature map `x(observation, action)` for a [`SoftmaxPolicy`].
pub trait Features {
    /// Write `x(obs, action)` into `out` (length = the policy dimension).
    fn features(&self, obs: &[f64], action: usize, out: &mut [f64]);
}

impl<F: Fn(&[f64], usize, &mut [f64])> Features for F {
    fn features(&self, obs: &[f64], action: usize, out: &mut [f64]) {
        self(obs, action, out);
    }
}

/// `π(a | s) ∝ exp(θ · x(s, a))`.
pub struct SoftmaxPolicy<F> {
    /// Policy parameters.
    pub theta: Vec<f64>,
    n_actions: usize,
    features: F,
}

impl<F> fmt::Debug for SoftmaxPolicy<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SoftmaxPolicy")
            .field("theta", &self.theta)
            .field("n_actions", &self.n_actions)
            .finish_non_exhaustive()
    }
}

impl<F: Features> SoftmaxPolicy<F> {
    /// A policy over `n_actions` actions with initial parameters `theta`.
    pub fn new(theta: Vec<f64>, n_actions: usize, features: F) -> Self {
        Self {
            theta,
            n_actions,
            features,
        }
    }

    /// Features `x(obs, a)` for every action, as rows of length `theta.len()`.
    fn feature_rows(&self, obs: &[f64]) -> Vec<Vec<f64>> {
        (0..self.n_actions)
            .map(|a| {
                let mut x = vec![0.0; self.theta.len()];
                self.features.features(obs, a, &mut x);
                x
            })
            .collect()
    }

    fn probs_from(&self, rows: &[Vec<f64>]) -> Vec<f64> {
        let h: Vec<f64> = rows
            .iter()
            .map(|x| x.iter().zip(&self.theta).map(|(a, b)| a * b).sum())
            .collect();
        // Subtract the max before exponentiating, for numerical safety.
        let m = h.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = h.iter().map(|v| (v - m).exp()).collect();
        let z: f64 = e.iter().sum();
        e.into_iter().map(|v| v / z).collect()
    }

    /// Action probabilities `π(· | obs)`.
    pub fn probs(&self, obs: &[f64]) -> Vec<f64> {
        self.probs_from(&self.feature_rows(obs))
    }

    /// Draw an action from `π(· | obs)`.
    pub fn sample<R: Rng + ?Sized>(&self, obs: &[f64], rng: &mut R) -> usize {
        sample_index(&self.probs(obs), rng)
    }

    /// The score function `∇_θ ln π(action | obs)`.
    pub fn grad_log(&self, obs: &[f64], action: usize) -> Vec<f64> {
        let rows = self.feature_rows(obs);
        let p = self.probs_from(&rows);
        let mut g = rows[action].clone();
        for (row, pb) in rows.iter().zip(&p) {
            for (gi, xi) in g.iter_mut().zip(row) {
                *gi -= pb * xi;
            }
        }
        g
    }
}

/// Draw an index with the given probabilities (which should sum to 1).
pub fn sample_index<R: Rng + ?Sized>(probs: &[f64], rng: &mut R) -> usize {
    let u: f64 = rng.random();
    let mut acc = 0.0;
    for (i, p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    probs.len() - 1
}

/// Settings for [`reinforce`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReinforceConfig {
    /// Number of training episodes.
    pub episodes: usize,
    /// Policy step size `α_θ`.
    pub alpha: f64,
    /// Discount `γ`.
    pub gamma: f64,
    /// Step size `α_w` of a learned baseline `b(s) = w · obs`, or `None` for
    /// plain REINFORCE.
    pub baseline_alpha: Option<f64>,
}

/// REINFORCE (Monte Carlo policy gradient): after each episode, for every step
/// `θ += α γᵗ (Gₜ − b(sₜ)) ∇ ln π(aₜ | sₜ)`. With a baseline, `b(s) = w · obs`
/// is fitted to the returns by `w += α_w (Gₜ − b(sₜ)) obs`.
///
/// Updates `policy` in place and returns each episode's undiscounted return.
pub fn reinforce<E, F, R>(
    env: &mut E,
    policy: &mut SoftmaxPolicy<F>,
    cfg: &ReinforceConfig,
    rng: &mut R,
) -> Vec<f64>
where
    E: DiscreteActions,
    F: Features,
    R: Rng + ?Sized,
{
    let mut w = vec![0.0; env.observation_dim()];
    let mut returns = Vec::with_capacity(cfg.episodes);
    let mut episode: Vec<(Vec<f64>, usize, f64)> = Vec::new();
    for _ in 0..cfg.episodes {
        episode.clear();
        let mut obs = env.reset(rng);
        loop {
            let a = policy.sample(&obs, rng);
            let step = env.step(a);
            let done = step.done();
            episode.push((obs, a, step.reward));
            obs = step.observation;
            if done {
                break;
            }
        }

        // Returns-to-go Gₜ, computed backward.
        let mut g = vec![0.0; episode.len()];
        let mut acc = 0.0;
        for (t, (_, _, r)) in episode.iter().enumerate().rev() {
            acc = r + cfg.gamma * acc;
            g[t] = acc;
        }

        let mut discount = 1.0;
        for ((s, a, _), &gt) in episode.iter().zip(&g) {
            let mut delta = gt;
            if let Some(alpha_w) = cfg.baseline_alpha {
                let b: f64 = w.iter().zip(s).map(|(wi, xi)| wi * xi).sum();
                delta -= b;
                for (wi, xi) in w.iter_mut().zip(s) {
                    *wi += alpha_w * delta * xi;
                }
            }
            let score = policy.grad_log(s, *a);
            for (th, sc) in policy.theta.iter_mut().zip(score) {
                *th += cfg.alpha * discount * delta * sc;
            }
            discount *= cfg.gamma;
        }
        returns.push(episode.iter().map(|(_, _, r)| r).sum());
    }
    returns
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::corridor::{RIGHT, ShortCorridor};

    /// Sutton & Barto's aliased features: `x(s, right) = [1, 0]`, `x(s, left) = [0, 1]`.
    fn one_hot_action(_obs: &[f64], a: usize, out: &mut [f64]) {
        out.fill(0.0);
        out[usize::from(a != RIGHT)] = 1.0;
    }

    type FeatureFn = fn(&[f64], usize, &mut [f64]);

    /// Start, like the book, from a nearly deterministic policy: P(right) = 0.05.
    fn corridor_policy() -> SoftmaxPolicy<FeatureFn> {
        let logit = (0.05f64 / 0.95).ln();
        SoftmaxPolicy::new(vec![logit, 0.0], 2, one_hot_action)
    }

    #[test]
    fn score_function_matches_finite_differences() {
        let mut pol = SoftmaxPolicy::new(
            vec![0.3, -0.7, 1.1],
            3,
            |obs: &[f64], a: usize, out: &mut [f64]| {
                out.fill(0.0);
                out[a] = obs[0];
            },
        );
        let obs = [0.8];
        let g = pol.grad_log(&obs, 1);
        for (i, gi) in g.iter().enumerate() {
            let h = 1e-6;
            pol.theta[i] += h;
            let up = pol.probs(&obs)[1].ln();
            pol.theta[i] -= 2.0 * h;
            let down = pol.probs(&obs)[1].ln();
            pol.theta[i] += h;
            assert!((gi - (up - down) / (2.0 * h)).abs() < 1e-6);
        }
    }

    /// The value surface is flat near the optimum, so judge by expected return
    /// (as S&B do): within 1 of `v* ≈ −11.66`.
    fn near_optimal(p: f64) -> bool {
        let best = ShortCorridor::expected_return(ShortCorridor::OPTIMAL_P_RIGHT);
        ShortCorridor::expected_return(p) > best - 1.0
    }

    fn train(baseline_alpha: Option<f64>, alpha: f64, seed: u64) -> (f64, Vec<f64>) {
        let mut pol = corridor_policy();
        let cfg = ReinforceConfig {
            episodes: 1000,
            alpha,
            gamma: 1.0,
            baseline_alpha,
        };
        let mut rng = StdRng::seed_from_u64(seed);
        let returns = reinforce(&mut ShortCorridor::default(), &mut pol, &cfg, &mut rng);
        (pol.probs(&[1.0])[RIGHT], returns)
    }

    #[test]
    fn reinforce_finds_the_stochastic_optimum() {
        for seed in 0..5 {
            let (p, _) = train(None, 2f64.powi(-13), seed);
            assert!(
                near_optimal(p),
                "seed {seed}: P(right) = {p:.3}, expected return {:.2}",
                ShortCorridor::expected_return(p)
            );
        }
    }

    #[test]
    fn baseline_learns_faster() {
        // S&B Fig. 13.2 step sizes: α_θ = 2⁻⁹ with baseline vs 2⁻¹³ without.
        let early = |r: &[f64]| r[..200].iter().sum::<f64>() / 200.0;
        let (mut plain, mut based) = (0.0, 0.0);
        for seed in 0..10 {
            plain += early(&train(None, 2f64.powi(-13), seed).1);
            based += early(&train(Some(2f64.powi(-6)), 2f64.powi(-9), seed).1);
        }
        assert!(based > plain, "baseline {based:.0} vs plain {plain:.0}");
        let (p, _) = train(Some(2f64.powi(-6)), 2f64.powi(-9), 0);
        assert!(
            near_optimal(p),
            "P(right) = {p:.3}, expected return {:.2}",
            ShortCorridor::expected_return(p)
        );
    }
}
