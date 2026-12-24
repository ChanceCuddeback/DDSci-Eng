//! Shared pieces for the Chapter 11 (2nd ed.) deep RL examples: a small MLP on
//! Burn, conversions between `skeg-lab-rl`'s `f64` vectors and tensors, cart-pole
//! evaluation, and the learning-curve figure.

use std::path::Path;

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{log_softmax, relu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};
use rand::Rng;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab_rl::{CartPole, Environment};

/// Two hidden `ReLU` layers: `[batch, input] → [batch, output]`.
#[derive(Module, Debug)]
pub struct Mlp {
    l1: Linear,
    l2: Linear,
    out: Linear,
}

impl Mlp {
    /// Fresh weights on `device`.
    pub fn new(input: usize, hidden: usize, output: usize, device: &Device) -> Self {
        Self {
            l1: LinearConfig::new(input, hidden).init(device),
            l2: LinearConfig::new(hidden, hidden).init(device),
            out: LinearConfig::new(hidden, output).init(device),
        }
    }

    /// Forward pass.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = relu(self.l1.forward(x));
        let x = relu(self.l2.forward(x));
        self.out.forward(x)
    }
}

/// Stack equal-length rows into a `[rows, dim]` f32 tensor.
pub fn batch_tensor<'a>(
    rows: impl ExactSizeIterator<Item = &'a [f64]>,
    device: &Device,
) -> Tensor<2> {
    let n = rows.len();
    let mut dim = 0;
    let mut flat = Vec::new();
    for r in rows {
        dim = r.len();
        flat.extend(r.iter().map(|&v| v as f32));
    }
    Tensor::from_data(TensorData::new(flat, [n, dim]), device)
}

/// A `[n, 1]` float column.
pub fn column(values: Vec<f32>, device: &Device) -> Tensor<2> {
    let n = values.len();
    Tensor::from_data(TensorData::new(values, [n, 1]), device)
}

/// A `[n, 1]` integer column of action indices, for `gather`.
///
/// # Panics
///
/// If an index does not fit in `i64` (impossible for real action counts).
pub fn index_column(indices: &[usize], device: &Device) -> Tensor<2, Int> {
    let v: Vec<i64> = indices
        .iter()
        .map(|&a| i64::try_from(a).expect("action index fits in i64"))
        .collect();
    Tensor::from_data(TensorData::new(v, [indices.len(), 1]), device)
}

/// Copy a float tensor's elements out, in row-major order.
pub fn to_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().iter::<f32>().collect()
}

/// Per row, the index of the largest entry.
///
/// # Panics
///
/// If the backend returns a negative index.
pub fn argmax_rows(t: Tensor<2>) -> Vec<usize> {
    t.argmax(1)
        .into_data()
        .iter::<i64>()
        .map(|i| usize::try_from(i).expect("non-negative index"))
        .collect()
}

/// Trailing moving average over `w` entries.
pub fn moving_average(x: &[f64], w: usize) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            let s = &x[i.saturating_sub(w.max(1) - 1)..=i];
            s.iter().sum::<f64>() / s.len() as f64
        })
        .collect()
}

/// Whether the mean of the last `window` returns has reached `threshold`.
pub fn solved(returns: &[f64], window: usize, threshold: f64) -> bool {
    returns.len() >= window
        && returns[returns.len() - window..].iter().sum::<f64>() / window as f64 >= threshold
}

/// Run one episode with `act`; returns the pole angle `θ − π` at every step.
pub fn rollout_angles<R: Rng + ?Sized>(
    env: &mut CartPole,
    rng: &mut R,
    mut act: impl FnMut(&[f64]) -> usize,
) -> Vec<f64> {
    let mut obs = env.reset(rng);
    let mut angles = vec![obs[2]];
    loop {
        let s = env.step(act(&obs));
        angles.push(s.observation[2]);
        if s.done() {
            return angles;
        }
        obs = s.observation;
    }
}

/// Run `episodes` episodes with `act` and print mean and worst episode length.
pub fn report_evaluation<R: Rng + ?Sized>(
    label: &str,
    env: &mut CartPole,
    rng: &mut R,
    episodes: usize,
    mut act: impl FnMut(&[f64]) -> usize,
) {
    let lengths: Vec<usize> = (0..episodes)
        .map(|_| rollout_angles(env, rng, &mut act).len() - 1)
        .collect();
    println!(
        "{label} over {episodes} episodes: mean length {:.1}, min {} (max {})",
        lengths.iter().sum::<usize>() as f64 / episodes as f64,
        lengths.iter().min().copied().unwrap_or(0),
        env.max_steps
    );
}

/// Learning curve (left) and one evaluation rollout's pole angle (right).
pub fn cartpole_figure(
    path: &Path,
    algorithm: &str,
    returns: &[f64],
    window: usize,
    env: &CartPole,
    angles: &[f64],
) -> anyhow::Result<()> {
    let episodes: Vec<f64> = (1..=returns.len()).map(|k| k as f64).collect();
    let time: Vec<f64> = (0..angles.len()).map(|k| k as f64 * env.dt).collect();
    let t_end = time.last().copied().unwrap_or(0.0);
    let limit = env.angle_limit.to_degrees();
    let angles_deg: Vec<f64> = angles.iter().map(|a| a.to_degrees()).collect();
    Figure::new(1, 2)
        .panel_size(600, 420)
        .panel(
            LinePlot::new()
                .title(format!("{algorithm} learning curve"))
                .x_label("Episode")
                .y_label("Return (steps balanced)")
                .series(Series::line(&episodes, returns).label("episode"))
                .series(
                    Series::line(&episodes, &moving_average(returns, window))
                        .width(3)
                        .label(format!("mean of last {window}")),
                ),
        )
        .panel(
            LinePlot::new()
                .title("Learned policy rollout")
                .x_label("Time (s)")
                .y_label("Pole angle from upright (deg)")
                .y_range(-limit * 1.1, limit * 1.1)
                .series(Series::line(&time, &angles_deg))
                .series(Series::line(&[0.0, t_end], &[limit, limit]).dashed())
                .series(Series::line(&[0.0, t_end], &[-limit, -limit]).dashed()),
        )
        .save(path)?;
    println!("Wrote {}", path.display());
    Ok(())
}

/// A policy network (logits over actions) and a value network `V(s)`, trained by
/// one optimizer. The two share no weights, so the critic's loss cannot disturb
/// the actor's features.
#[derive(Module, Debug)]
pub struct ActorCritic {
    /// `[batch, obs] → [batch, actions]` logits.
    pub actor: Mlp,
    /// `[batch, obs] → [batch, 1]` state values.
    pub critic: Mlp,
}

impl ActorCritic {
    /// Fresh weights on `device`.
    pub fn new(obs_dim: usize, hidden: usize, n_actions: usize, device: &Device) -> Self {
        Self {
            actor: Mlp::new(obs_dim, hidden, n_actions, device),
            critic: Mlp::new(obs_dim, hidden, 1, device),
        }
    }

    /// Action probabilities for one observation.
    pub fn probs(&self, obs: &[f64], device: &Device) -> Vec<f64> {
        let logits = self
            .actor
            .forward(batch_tensor(std::iter::once(obs), device));
        to_vec(softmax(logits, 1))
            .into_iter()
            .map(f64::from)
            .collect()
    }

    /// The most likely action for one observation (for evaluation).
    pub fn greedy(&self, obs: &[f64], device: &Device) -> usize {
        argmax_rows(
            self.actor
                .forward(batch_tensor(std::iter::once(obs), device)),
        )[0]
    }

    /// The policy-gradient loss on a batch, with `advantages` treated as constants:
    /// `−mean(Â ln π(a|s)) + c_v · mean((V(s) − target)²) − c_e · mean(entropy)`.
    /// Returns the scalar loss and the mean policy entropy (for logging).
    pub fn loss(
        &self,
        batch: &PgBatch,
        value_coef: f32,
        entropy_coef: f32,
        device: &Device,
    ) -> (Tensor<1>, f32) {
        let s = batch_tensor(batch.observations.iter().map(Vec::as_slice), device);
        let log_p = log_softmax(self.actor.forward(s.clone()), 1);
        let log_p_a = log_p
            .clone()
            .gather(1, index_column(&batch.actions, device));
        let entropy = log_p.clone().exp().mul(log_p).sum_dim(1).neg().mean();

        let policy_loss = log_p_a
            .mul(column(batch.advantages.clone(), device))
            .mean()
            .neg();
        let value_loss = self
            .critic
            .forward(s)
            .sub(column(batch.value_targets.clone(), device))
            .square()
            .mean();
        let entropy_value = to_vec(entropy.clone().detach())[0];
        let loss = policy_loss
            .add(value_loss.mul_scalar(value_coef))
            .sub(entropy.mul_scalar(entropy_coef));
        (loss, entropy_value)
    }
}

/// One batch of on-policy experience for [`ActorCritic::loss`].
#[derive(Clone, Debug, Default)]
pub struct PgBatch {
    /// Observations `sₜ`.
    pub observations: Vec<Vec<f64>>,
    /// Actions `aₜ`.
    pub actions: Vec<usize>,
    /// Advantage estimates `Âₜ` (weights on `∇ ln π`).
    pub advantages: Vec<f32>,
    /// Regression targets for `V(sₜ)`.
    pub value_targets: Vec<f32>,
}

/// Shift and scale to zero mean and unit variance (a standard variance reduction
/// for policy gradients; it changes the step size, not the direction on average).
pub fn normalize(x: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
    let std = var.sqrt().max(1e-8);
    for v in x.iter_mut() {
        *v = (*v - mean) / std;
    }
}
