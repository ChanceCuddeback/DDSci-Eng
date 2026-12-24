//! Advantage actor-critic (A2C) with generalized advantage estimation on the
//! cart-pole (2nd ed., Ch. 11).
//!
//! REINFORCE waits for each episode to end and weights `∇ ln π` by the full
//! return. An actor-critic instead updates every `ROLLOUT` steps, bootstrapping
//! from the critic: the one-step TD error `δₜ = rₜ + γ V(sₜ₊₁) − V(sₜ)` is a
//! low-variance (but biased) advantage estimate. GAE (Schulman et al., 2016)
//! blends multi-step versions, `Âₜ = Σₖ (γλ)ᵏ δₜ₊ₖ`: `λ = 0` is pure one-step TD,
//! `λ = 1` recovers the Monte Carlo advantage `Gₜ − V(sₜ)`.
//!
//! Unlike the REINFORCE example, episodes cut off at the time limit bootstrap from
//! `V` of the final state, since the pole had not actually fallen.
//!
//! On this short task A2C is not reliably better than REINFORCE with a baseline:
//! over seeds 0–2 it solved in 80k–136k steps, and the greedy policy sometimes
//! still drops the pole (worst evaluation episode 276 steps on seed 1), whereas
//! REINFORCE solved in 780–880 episodes with perfect evaluations. Bootstrapping
//! trades variance for bias from a critic that is still learning; the payoff
//! grows with longer horizons and with many parallel environments.
//!
//! Run: `cargo run --release -p ch11-rl --bin actor_critic_cartpole`

use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::Device;
use ch11_rl::{
    ActorCritic, PgBatch, batch_tensor, cartpole_figure, normalize, report_evaluation,
    rollout_angles, solved, to_vec,
};
use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_rl::{CartPole, DiscreteActions, Environment, sample_index};

const TOTAL_STEPS: usize = 300_000;
const ROLLOUT: usize = 64;
const GAMMA: f32 = 0.99;
const LAMBDA: f32 = 0.95;
const LR: f64 = 3e-3;
const HIDDEN: usize = 64;
const VALUE_COEF: f32 = 0.5;
const ENTROPY_COEF: f32 = 0.01;
const WINDOW: usize = 20;
const SOLVED: f64 = 475.0;

/// What GAE needs from each step of a rollout.
struct StepRecord {
    reward: f32,
    next_observation: Vec<f64>,
    /// The pole fell: no bootstrapping from the next state.
    terminated: bool,
    /// The episode ended here for any reason: advantages do not flow across.
    done: bool,
}

/// GAE advantages and value targets for one rollout, given `V(sₜ)` and `V(sₜ₊₁)`.
fn gae(steps: &[StepRecord], values: &[f32], next_values: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut adv = vec![0.0; steps.len()];
    let mut acc = 0.0;
    for t in (0..steps.len()).rev() {
        let st = &steps[t];
        let bootstrap = if st.terminated {
            0.0
        } else {
            GAMMA * next_values[t]
        };
        let delta = st.reward + bootstrap - values[t];
        if st.done {
            acc = 0.0;
        }
        acc = delta + GAMMA * LAMBDA * acc;
        adv[t] = acc;
    }
    let targets = adv.iter().zip(values).map(|(a, v)| a + v).collect();
    (adv, targets)
}

fn main() -> anyhow::Result<()> {
    let mut rng = StdRng::seed_from_u64(0);
    let device = Device::flex();
    device.seed(0);
    let train_device = device.clone().autodiff();

    let mut env = CartPole::default();
    let mut model = ActorCritic::new(
        env.observation_dim(),
        HIDDEN,
        env.num_actions(),
        &train_device,
    );
    let mut optim = AdamConfig::new().init();

    let mut returns: Vec<f64> = Vec::new();
    let mut ep_return = 0.0;
    let mut obs = env.reset(&mut rng);
    let start = std::time::Instant::now();
    let mut t = 0;

    while t < TOTAL_STEPS && !solved(&returns, WINDOW, SOLVED) {
        // Roll the current policy forward ROLLOUT steps, across episode boundaries.
        let policy = model.valid();
        let mut batch = PgBatch::default();
        let mut steps = Vec::with_capacity(ROLLOUT);
        for _ in 0..ROLLOUT {
            let a = sample_index(&policy.probs(&obs, &device), &mut rng);
            let step = env.step(a);
            ep_return += step.reward;
            let done = step.done();
            batch.observations.push(obs);
            batch.actions.push(a);
            steps.push(StepRecord {
                reward: step.reward as f32,
                next_observation: step.observation.clone(),
                terminated: step.terminated,
                done,
            });
            obs = if done {
                returns.push(ep_return);
                ep_return = 0.0;
                env.reset(&mut rng)
            } else {
                step.observation
            };
        }
        t += ROLLOUT;

        let s = batch_tensor(batch.observations.iter().map(Vec::as_slice), &device);
        let s_next = batch_tensor(steps.iter().map(|r| r.next_observation.as_slice()), &device);
        let values = to_vec(policy.critic.forward(s));
        let next_values = to_vec(policy.critic.forward(s_next));
        let (mut adv, targets) = gae(&steps, &values, &next_values);
        normalize(&mut adv);
        batch.advantages = adv;
        batch.value_targets = targets;

        let (loss, entropy) = model.loss(&batch, VALUE_COEF, ENTROPY_COEF, &train_device);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(LR, model, grads);

        if t.is_multiple_of(ROLLOUT * 100) {
            let recent = &returns[returns.len().saturating_sub(WINDOW)..];
            println!(
                "step {t:>6}  episode {:>4}  entropy {entropy:.3}  mean return (last {WINDOW}) = {:.1}",
                returns.len(),
                recent.iter().sum::<f64>() / recent.len().max(1) as f64
            );
        }
    }
    if solved(&returns, WINDOW, SOLVED) {
        println!("Solved at step {t} after {} episodes.", returns.len());
    } else {
        println!("Not solved after {t} steps ({} episodes).", returns.len());
    }
    println!("Training took {:.1} s", start.elapsed().as_secs_f64());

    let policy = model.valid();
    let mut eval_rng = StdRng::seed_from_u64(1);
    let act = |obs: &[f64]| policy.greedy(obs, &device);
    report_evaluation("Greedy policy", &mut env, &mut eval_rng, 20, act);
    let angles = rollout_angles(&mut env, &mut eval_rng, act);
    cartpole_figure(
        &skeg_lab_examples::output_path("ch11", "actor_critic_cartpole.png"),
        "A2C (GAE)",
        &returns,
        WINDOW,
        &env,
        &angles,
    )
}
