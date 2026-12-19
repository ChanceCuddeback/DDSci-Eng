//! Deep Q-learning (DQN) on the cart-pole (2nd ed., Ch. 11).
//!
//! A two-hidden-layer network approximates `Q(s, a)` for the two push directions.
//! Training follows Mnih et al. (2015): ε-greedy exploration, experience replay,
//! and a periodically synced target network for the bootstrapped target
//! `y = r + γ (1 − terminal) maxₐ' Q_target(s', a')`.
//!
//! The environment is [`dds_rl::CartPole`], the book's cart-pendulum model (Ch. 8)
//! wrapped as a Gymnasium-style task. Tensors run on Burn's pure-Rust `flex` CPU
//! backend.
//!
//! Run: `cargo run --release -p ch11-rl --bin dqn_cartpole`

use burn::module::Module;
use burn::nn::loss::{HuberLoss, HuberLossConfig, Reduction};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::relu;
use burn::tensor::{Device, Int, Tensor, TensorData};
use dds::plot::{Figure, LinePlot, Series};
use dds_rl::{CartPole, DiscreteActions, Environment, LinearSchedule, ReplayBuffer, Transition};
use rand::{RngExt, SeedableRng, rngs::StdRng};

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

/// `Q(s, ·)`: observation → one value per action.
#[derive(Module, Debug)]
struct QNet {
    l1: Linear,
    l2: Linear,
    out: Linear,
}

impl QNet {
    fn new(obs_dim: usize, actions: usize, hidden: usize, device: &Device) -> Self {
        Self {
            l1: LinearConfig::new(obs_dim, hidden).init(device),
            l2: LinearConfig::new(hidden, hidden).init(device),
            out: LinearConfig::new(hidden, actions).init(device),
        }
    }

    /// `[batch, obs_dim] → [batch, actions]`.
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = relu(self.l1.forward(x));
        let x = relu(self.l2.forward(x));
        self.out.forward(x)
    }
}

/// Stack observations into a `[rows, dim]` f32 tensor.
fn batch_tensor<'a>(rows: impl ExactSizeIterator<Item = &'a [f64]>, device: &Device) -> Tensor<2> {
    let n = rows.len();
    let mut dim = 0;
    let mut flat = Vec::new();
    for r in rows {
        dim = r.len();
        flat.extend(r.iter().map(|&v| v as f32));
    }
    Tensor::from_data(TensorData::new(flat, [n, dim]), device)
}

fn greedy_action(net: &QNet, obs: &[f64], device: &Device) -> usize {
    let q = net.forward(batch_tensor(std::iter::once(obs), device));
    let a = q.argmax(1).into_data();
    a.iter::<i64>().next().expect("one action") as usize
}

/// Run one greedy episode; returns its length and the pole angle `θ − π` per step.
fn greedy_rollout(net: &QNet, env: &mut CartPole, rng: &mut StdRng, device: &Device) -> Vec<f64> {
    let mut obs = env.reset(rng);
    let mut angles = vec![obs[2]];
    loop {
        let s = env.step(greedy_action(net, &obs, device));
        angles.push(s.observation[2]);
        if s.done() {
            return angles;
        }
        obs = s.observation;
    }
}

fn main() -> anyhow::Result<()> {
    let h = &HYPER;
    let mut rng = StdRng::seed_from_u64(0);
    let device = Device::flex();
    device.seed(0);
    let train_device = device.clone().autodiff();

    let mut env = CartPole::default();
    let (obs_dim, n_actions) = (env.observation_dim(), env.num_actions());

    let mut online = QNet::new(obs_dim, n_actions, h.hidden, &train_device);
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

        if n_solved(&returns, h.window, h.solved) {
            println!("Solved at step {t} after {} episodes.", returns.len());
            break;
        }

        if t >= h.warmup && t.is_multiple_of(h.train_every) {
            let batch = replay.sample(h.batch, &mut rng);

            // Bootstrapped targets, computed without gradients on the plain device.
            let next = batch_tensor(batch.iter().map(|b| b.next_observation.as_slice()), &device);
            let q_next = target
                .forward(next)
                .max_dim(1)
                .into_data()
                .try_to_vec::<f32>()
                .expect("float tensor");
            let y: Vec<f32> = batch
                .iter()
                .zip(&q_next)
                .map(|(b, &qn)| {
                    let bootstrap = if b.terminal { 0.0 } else { h.gamma * qn };
                    b.reward as f32 + bootstrap
                })
                .collect();
            let y = Tensor::<2>::from_data(TensorData::new(y, [h.batch, 1]), &train_device);

            // Q(s, a) for the actions actually taken.
            let s = batch_tensor(
                batch.iter().map(|b| b.observation.as_slice()),
                &train_device,
            );
            let a: Vec<i64> = batch
                .iter()
                .map(|b| i64::try_from(b.action).expect("action index fits in i64"))
                .collect();
            let a = Tensor::<2, Int>::from_data(TensorData::new(a, [h.batch, 1]), &train_device);
            let q = online.forward(s).gather(1, a);

            let loss = huber.forward(q, y, Reduction::Mean);
            let grads = GradientsParams::from_grads(loss.backward(), &online);
            online = optim.step(h.lr, online, grads);
        }

        if t.is_multiple_of(h.target_sync) {
            target = online.valid();
        }
    }
    println!("Training took {:.1} s", start.elapsed().as_secs_f64());

    // Evaluate the greedy policy on fresh episodes.
    let policy = online.valid();
    let mut eval_rng = StdRng::seed_from_u64(1);
    let eval: Vec<usize> = (0..20)
        .map(|_| greedy_rollout(&policy, &mut env, &mut eval_rng, &device).len() - 1)
        .collect();
    println!(
        "Greedy policy over 20 episodes: mean length {:.1}, min {} (max {})",
        eval.iter().sum::<usize>() as f64 / eval.len() as f64,
        eval.iter().min().copied().unwrap_or(0),
        env.max_steps
    );

    // Figure: learning curve and one greedy rollout.
    let episodes: Vec<f64> = (1..=returns.len()).map(|k| k as f64).collect();
    let smooth: Vec<f64> = (0..returns.len())
        .map(|i| {
            let w = &returns[i.saturating_sub(h.window - 1)..=i];
            w.iter().sum::<f64>() / w.len() as f64
        })
        .collect();
    let angles = greedy_rollout(&policy, &mut env, &mut eval_rng, &device);
    let time: Vec<f64> = (0..angles.len()).map(|k| k as f64 * env.dt).collect();
    let limit = env.angle_limit.to_degrees();
    let angles_deg: Vec<f64> = angles.iter().map(|a| a.to_degrees()).collect();

    let path = dds_examples::output_path("ch11", "dqn_cartpole.png");
    Figure::new(1, 2)
        .panel_size(600, 420)
        .panel(
            LinePlot::new()
                .title("DQN learning curve")
                .x_label("Episode")
                .y_label("Return (steps balanced)")
                .series(Series::line(&episodes, &returns).label("episode"))
                .series(
                    Series::line(&episodes, &smooth)
                        .width(3)
                        .label(format!("mean of last {}", h.window)),
                ),
        )
        .panel(
            LinePlot::new()
                .title("Greedy policy rollout")
                .x_label("Time (s)")
                .y_label("Pole angle from upright (deg)")
                .y_range(-limit * 1.1, limit * 1.1)
                .series(Series::line(&time, &angles_deg))
                .series(Series::line(&[0.0, time[time.len() - 1]], &[limit, limit]).dashed())
                .series(Series::line(&[0.0, time[time.len() - 1]], &[-limit, -limit]).dashed()),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}

/// Whether the mean of the last `window` returns has reached `threshold`.
fn n_solved(returns: &[f64], window: usize, threshold: f64) -> bool {
    returns.len() >= window
        && returns[returns.len() - window..].iter().sum::<f64>() / window as f64 >= threshold
}
