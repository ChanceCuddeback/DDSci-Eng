//! Reinforcement learning (Brunton & Kutz, 2nd ed., Ch. 11).
//!
//! * [`env`](mod@env): the agent–environment loop as traits, Gymnasium-style.
//! * [`mdp`]: finite MDPs solved by dynamic programming (value and policy
//!   iteration) when the model is known.
//! * [`tabular`]: model-free control from samples: Monte Carlo, SARSA, Q-learning.
//! * [`gridworld`]: grid worlds usable both as MDPs and as environments.
//! * [`cartpole`]: cart-pole balancing on the book's cart-pendulum model.
//! * [`replay`], [`schedule`]: experience replay and ε schedules for deep RL.
//!
//! This crate has no neural-network dependency. Deep agents (DQN) live in the
//! chapter examples, which bring their own tensor library.

pub mod cartpole;
pub mod env;
pub mod gridworld;
pub mod mdp;
pub mod replay;
pub mod schedule;
pub mod tabular;

pub use cartpole::CartPole;
pub use env::{DiscreteActions, DiscreteStates, Environment, Step};
pub use gridworld::{Cell, GridWorld};
pub use mdp::{
    DpSolution, FiniteMdp, Outcome, policy_evaluation, policy_iteration, value_iteration,
};
pub use replay::{ReplayBuffer, Transition};
pub use schedule::LinearSchedule;
pub use tabular::{
    QTable, TabularConfig, Training, epsilon_greedy, monte_carlo_control, q_learning, rollout,
    sarsa,
};
