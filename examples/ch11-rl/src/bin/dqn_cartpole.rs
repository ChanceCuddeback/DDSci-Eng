//! Deep Q-learning (DQN) on the cart-pole (2nd ed., Ch. 11).
//!
//! A two-hidden-layer network approximates `Q(s, a)` for the two push directions.
//! Training follows Mnih et al. (2015): ε-greedy exploration, experience replay,
//! and a periodically synced target network for the bootstrapped target
//! `y = r + γ (1 − terminal) maxₐ' Q_target(s', a')`.
//!
//! The environment is [`skeg_lab_rl::CartPole`], the book's cart-pendulum model (Ch. 8)
//! wrapped as a Gymnasium-style task. Tensors run on Burn's pure-Rust `flex` CPU
//! backend.
//!
//! Run: `cargo run --release -p ch11-rl --bin dqn_cartpole`

use burn::module::Module;
use burn::nn::loss::{HuberLoss, HuberLossConfig, Reduction};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::Device;
use ch11_rl::{
    Mlp, argmax_rows, batch_tensor, cartpole_figure, column, index_column, report_evaluation,
    rollout_angles, solved, to_vec,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg_lab_rl::{
    CartPole, DiscreteActions, Environment, LinearSchedule, ReplayBuffer, Transition,
};

/// Training hyperparameters (`CleanRL`'s `CartPole-v1` defaults, lightly adjusted).
struct Hyper {
    total_steps: usize,
    buffer: usize,
    batch: usize,
    gamma: f32,
    lr: f64,
    /// Environment steps collected before learning starts.
    warmup: usize,
    /// One gradient step every `train_every` environment steps.
    train_every: usize,
    /// Copy online weights to the target network every this many steps.
    target_sync: usize,
    epsilon: LinearSchedule,
    hidden: usize,
    /// Stop once the mean return over the last `window` episodes reaches `solved`.
    window: usize,
    solved: f64,
}

const HYPER: Hyper = Hyper {
    total_steps: 100_000,
    buffer: 20_000,
    batch: 128,
    gamma: 0.99,
    lr: 2.5e-4,
    warmup: 2_000,
    train_every: 4,
    target_sync: 500,
    epsilon: LinearSchedule {
        start: 1.0,
        end: 0.05,
        steps: 25_000,
    },
    hidden: 128,
    window: 20,
    solved: 475.0,
};

fn greedy_action(net: &Mlp, obs: &[f64], device: &Device) -> usize {
    argmax_rows(net.forward(batch_tensor(std::iter::once(obs), device)))[0]
}

fn main() -> anyhow::Result<()> {
    let h = &HYPER;
    let mut rng = StdRng::seed_from_u64(0);
    let device = Device::flex();
    device.seed(0);
    let train_device = device.clone().autodiff();

    let mut env = CartPole::default();
    let (obs_dim, n_actions) = (env.observation_dim(), env.num_actions());

    // Q(s, ·): observation → one value per action.
    let mut online = Mlp::new(obs_dim, h.hidden, n_actions, &train_device);
    let mut target = online.valid();
    let mut optim = AdamConfig::new().init();
    let huber: HuberLoss = HuberLossConfig::new(1.0).init();
    let mut replay = ReplayBuffer::new(h.buffer);

    let mut returns: Vec<f64> = Vec::new();
    let mut ep_return = 0.0;
    let mut obs = env.reset(&mut rng);
    let start = std::time::Instant::now();

    for t in 0..h.total_steps {
        // ε-greedy action from a gradient-free snapshot of the online network.
        let eps = h.epsilon.value(t);
        let action = if rng.random_bool(eps) {
            rng.random_range(0..n_actions)
        } else {
            greedy_action(&online.valid(), &obs, &device)
        };

        let step = env.step(action);
        ep_return += step.reward;
        replay.push(Transition {
            observation: obs,
            action,
            reward: step.reward,
            next_observation: step.observation.clone(),
            terminal: step.terminated,
        });
        obs = if step.done() {
            returns.push(ep_return);
            ep_return = 0.0;
            let n = returns.len();
            if n.is_multiple_of(10) {
                let recent = &returns[n.saturating_sub(h.window)..];
                println!(
                    "step {t:>6}  episode {n:>4}  ε = {eps:.2}  mean return (last {}) = {:.1}",
                    recent.len(),
                    recent.iter().sum::<f64>() / recent.len() as f64
                );
            }
            env.reset(&mut rng)
        } else {
            step.observation
        };

        if solved(&returns, h.window, h.solved) {
            println!("Solved at step {t} after {} episodes.", returns.len());
            break;
        }

        if t >= h.warmup && t.is_multiple_of(h.train_every) {
            let batch = replay.sample(h.batch, &mut rng);

            // Bootstrapped targets, computed without gradients on the plain device.
            let next = batch_tensor(batch.iter().map(|b| b.next_observation.as_slice()), &device);
            let q_next = to_vec(target.forward(next).max_dim(1));
            let y: Vec<f32> = batch
                .iter()
                .zip(&q_next)
                .map(|(b, &qn)| {
                    let bootstrap = if b.terminal { 0.0 } else { h.gamma * qn };
                    b.reward as f32 + bootstrap
                })
                .collect();

            // Q(s, a) for the actions actually taken.
            let s = batch_tensor(
                batch.iter().map(|b| b.observation.as_slice()),
                &train_device,
            );
            let actions: Vec<usize> = batch.iter().map(|b| b.action).collect();
            let q = online
                .forward(s)
                .gather(1, index_column(&actions, &train_device));

            let loss = huber.forward(q, column(y, &train_device), Reduction::Mean);
            let grads = GradientsParams::from_grads(loss.backward(), &online);
            online = optim.step(h.lr, online, grads);
        }

        if t.is_multiple_of(h.target_sync) {
            target = online.valid();
        }
    }
    println!("Training took {:.1} s", start.elapsed().as_secs_f64());

    let policy = online.valid();
    let mut eval_rng = StdRng::seed_from_u64(1);
    let act = |obs: &[f64]| greedy_action(&policy, obs, &device);
    report_evaluation("Greedy policy", &mut env, &mut eval_rng, 20, act);
    let angles = rollout_angles(&mut env, &mut eval_rng, act);
    cartpole_figure(
        &skeg_lab_examples::output_path("ch11", "dqn_cartpole.png"),
        "DQN",
        &returns,
        h.window,
        &env,
        &angles,
    )
}
