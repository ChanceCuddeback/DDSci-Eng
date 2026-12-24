//! REINFORCE with a learned baseline on the cart-pole (2nd ed., Ch. 11).
//!
//! The deep version of `skeg_lab_rl::reinforce`: a neural softmax policy, sampled for
//! a few whole episodes, then one gradient step on
//! `−mean((Gₜ − V(sₜ)) ln π(aₜ | sₜ))` while the critic `V` regresses on the
//! returns `Gₜ`. Autodiff computes the score `∇ ln π` that the linear version
//! writes out by hand.
//!
//! Two standard simplifications: the `γᵗ` factor in front of each term is
//! dropped (every step is weighted equally), and the advantages are normalized
//! per batch. Episodes cut off at the 500-step limit are treated as if they ended,
//! which slightly undervalues late states.
//!
//! Run: `cargo run --release -p ch11-rl --bin reinforce_cartpole`

use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::Device;
use ch11_rl::{
    ActorCritic, PgBatch, batch_tensor, cartpole_figure, normalize, report_evaluation,
    rollout_angles, solved, to_vec,
};
use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_rl::{CartPole, DiscreteActions, Environment, sample_index};

const MAX_EPISODES: usize = 3000;
const EPISODES_PER_UPDATE: usize = 4;
const GAMMA: f64 = 0.99;
const LR: f64 = 3e-3;
const HIDDEN: usize = 64;
const VALUE_COEF: f32 = 0.5;
const ENTROPY_COEF: f32 = 0.0;
const WINDOW: usize = 20;
const SOLVED: f64 = 475.0;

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
    let start = std::time::Instant::now();

    while returns.len() < MAX_EPISODES && !solved(&returns, WINDOW, SOLVED) {
        // Collect whole episodes with the current stochastic policy.
        let policy = model.valid();
        let mut batch = PgBatch::default();
        let mut returns_to_go: Vec<f32> = Vec::new();
        for _ in 0..EPISODES_PER_UPDATE {
            let mut obs = env.reset(&mut rng);
            let mut rewards = Vec::new();
            loop {
                let a = sample_index(&policy.probs(&obs, &device), &mut rng);
                let step = env.step(a);
                batch.observations.push(obs);
                batch.actions.push(a);
                rewards.push(step.reward);
                let done = step.done();
                obs = step.observation;
                if done {
                    break;
                }
            }
            returns.push(rewards.iter().sum());
            let mut g = vec![0.0f32; rewards.len()];
            let mut acc = 0.0;
            for (t, r) in rewards.iter().enumerate().rev() {
                acc = r + GAMMA * acc;
                g[t] = acc as f32;
            }
            returns_to_go.extend(g);
        }

        // Advantages Gₜ − V(sₜ) from the critic, without gradients.
        let s = batch_tensor(batch.observations.iter().map(Vec::as_slice), &device);
        let baseline = to_vec(policy.critic.forward(s));
        batch.advantages = returns_to_go
            .iter()
            .zip(&baseline)
            .map(|(g, v)| g - v)
            .collect();
        normalize(&mut batch.advantages);
        batch.value_targets = returns_to_go;

        let (loss, entropy) = model.loss(&batch, VALUE_COEF, ENTROPY_COEF, &train_device);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(LR, model, grads);

        let n = returns.len();
        if n.is_multiple_of(40) {
            let recent = &returns[n.saturating_sub(WINDOW)..];
            println!(
                "episode {n:>4}  entropy {entropy:.3}  mean return (last {WINDOW}) = {:.1}",
                recent.iter().sum::<f64>() / recent.len() as f64
            );
        }
    }
    let n = returns.len();
    if solved(&returns, WINDOW, SOLVED) {
        println!("Solved after {n} episodes.");
    } else {
        println!("Not solved after {n} episodes.");
    }
    println!("Training took {:.1} s", start.elapsed().as_secs_f64());

    let policy = model.valid();
    let mut eval_rng = StdRng::seed_from_u64(1);
    let act = |obs: &[f64]| policy.greedy(obs, &device);
    report_evaluation("Greedy policy", &mut env, &mut eval_rng, 20, act);
    let angles = rollout_angles(&mut env, &mut eval_rng, act);
    cartpole_figure(
        &skeg_lab_examples::output_path("ch11", "reinforce_cartpole.png"),
        "REINFORCE with baseline",
        &returns,
        WINDOW,
        &env,
        &angles,
    )
}
