//! Reinforcement learning (Brunton & Kutz, 2nd ed., Ch. 11).
//!
//! * [`env`](mod@env): the agent–environment loop as traits, Gymnasium-style.
//! * [`mdp`]: finite MDPs solved by dynamic programming (value and policy
//!   iteration) when the model is known.
//! * [`tabular`]: model-free control from samples: Monte Carlo, SARSA, Q-learning.
//! * [`policy_gradient`]: REINFORCE with a linear-softmax policy.
//! * [`hjb`]: optimal nonlinear control from the HJB equation on a grid, the
//!   continuous-time counterpart of the Bellman equation.
//! * [`gridworld`]: grid worlds usable both as MDPs and as environments.
//! * [`cartpole`]: cart-pole balancing on the book's cart-pendulum model.
//! * [`corridor`]: the short corridor, where the optimal policy is stochastic.
//! * [`replay`], [`schedule`]: experience replay and ε schedules for deep RL.
//!
//! This crate has no neural-network dependency. Deep agents (DQN, REINFORCE,
//! A2C) live in the chapter examples, which bring their own tensor library.

pub mod cartpole;
pub mod corridor;
pub mod env;
pub mod gridworld;
pub mod hjb;
pub mod mdp;
pub mod policy_gradient;
pub mod replay;
pub mod schedule;
pub mod tabular;

pub use cartpole::CartPole;
pub use corridor::ShortCorridor;
pub use env::{DiscreteActions, DiscreteStates, Environment, Step};
pub use gridworld::{Cell, GridWorld};
pub use hjb::{Axis, Grid2, HjbConfig, HjbSolution, solve_hjb};
pub use mdp::{
    DpSolution, FiniteMdp, Outcome, policy_evaluation, policy_iteration, value_iteration,
};
pub use policy_gradient::{Features, ReinforceConfig, SoftmaxPolicy, reinforce, sample_index};
pub use replay::{ReplayBuffer, Transition};
pub use schedule::LinearSchedule;
pub use tabular::{
    QTable, TabularConfig, Training, epsilon_greedy, monte_carlo_control, q_learning, rollout,
    sarsa,
};
