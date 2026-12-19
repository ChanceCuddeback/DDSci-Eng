//! Reinforcement learning building blocks (Brunton & Kutz, Ch. 11).
//!
//! * [`Environment`]: the agent–environment loop as a trait, Gymnasium-style.
//! * [`CartPole`]: the cart-pole balancing task on the book's [`CartPendulum`]
//!   model, integrated with RK4.
//! * [`ReplayBuffer`]: fixed-capacity experience replay for off-policy learners.
//! * [`LinearSchedule`]: linear annealing, e.g. for ε-greedy exploration.
//!
//! This crate has no neural-network dependency. Deep agents (DQN) live in the
//! chapter examples, which bring their own tensor library.
//!
//! [`CartPendulum`]: dds_dynamics::systems::CartPendulum

pub mod cartpole;
pub mod env;
pub mod replay;
pub mod schedule;

pub use cartpole::CartPole;
pub use env::{DiscreteActions, Environment, Step};
pub use replay::{ReplayBuffer, Transition};
pub use schedule::LinearSchedule;
