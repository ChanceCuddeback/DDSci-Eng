//! The agent–environment interface.

use rand::Rng;

/// The result of one environment step.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// Observation after the step.
    pub observation: Vec<f64>,
    /// Reward for the transition.
    pub reward: f64,
    /// The episode reached a terminal state (failure or goal). Bootstrapping stops here.
    pub terminated: bool,
    /// The episode was cut off by a time limit. The state is not terminal, so value
    /// targets should still bootstrap from `observation`.
    pub truncated: bool,
}

impl Step {
    /// Whether the episode is over for either reason.
    pub fn done(&self) -> bool {
        self.terminated || self.truncated
    }
}

/// An episodic environment, following Gymnasium's `reset`/`step` contract.
pub trait Environment {
    /// What the agent sends each step.
    type Action;

    /// Length of the observation vector.
    fn observation_dim(&self) -> usize;

    /// Start a new episode and return the first observation.
    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64>;

    /// Apply `action` and advance one step.
    ///
    /// Calling `step` after an episode ended (without [`reset`](Self::reset)) is a
    /// logic error; implementations may panic.
    fn step(&mut self, action: Self::Action) -> Step;
}

/// An environment with a finite action set `0..num_actions()`.
pub trait DiscreteActions: Environment<Action = usize> {
    /// Number of actions.
    fn num_actions(&self) -> usize;
}

/// An environment with a finite state set `0..num_states()`, for tabular methods.
///
/// The observation vector may carry the same information in another form (e.g.
/// grid coordinates for function approximation); tabular learners use
/// [`state`](Self::state) instead.
pub trait DiscreteStates: Environment {
    /// Number of states.
    fn num_states(&self) -> usize;
    /// Index of the current state (valid after [`Environment::reset`]).
    fn state(&self) -> usize;
}
