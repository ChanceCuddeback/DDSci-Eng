use num_traits::float::FloatCore;

/// How much time has passed since the last reading.
///
/// Nothing in this crate looks at a clock, so you have to say. That way, a recording gives the same
/// result every time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct Elapsed<T> {
    /// In seconds. 0 for the first reading.
    pub since_last: T,
    /// How far off the timestamp of this reading may be in either direction, in seconds. 0 if nothing
    /// is known about that.
    pub give_or_take: T,
}

impl<T: FloatCore> Elapsed<T> {
    /// So many seconds, with an exact timestamp.
    #[must_use]
    pub fn seconds(since_last: T) -> Self {
        Self {
            since_last,
            give_or_take: T::zero(),
        }
    }

    /// Whether these are times that can be: finite and not negative.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let valid = |time: T| time.is_finite() && time >= T::zero();
        valid(self.since_last) && valid(self.give_or_take)
    }
}

impl Elapsed<f32> {
    /// For the first reading, in single precision.
    pub const START: Self = Self {
        since_last: 0.0,
        give_or_take: 0.0,
    };
}

/// Turns a measurement into a command, again and again.
///
/// This is what [`Pid`](crate::pid::Pid) and the others have in common, so that a middleware can run
/// any of them. `surf::control::Timed` does.
pub trait Controller {
    /// What it computes with, such as `f32`.
    type Scalar;
    /// What it needs to know each time.
    type Input;
    /// What to do about it.
    type Output;
    /// Everything it remembers from one step to the next. Settings are not part of it.
    type State;

    /// Handles one input.
    ///
    /// `None` if the input makes no sense, such as NaN. Then nothing is remembered, and it is up to you
    /// what the actuator does. If it goes on for long, switch the actuator off.
    fn step(&mut self, input: &Self::Input, time: Elapsed<Self::Scalar>) -> Option<Self::Output>;

    /// A copy of what it remembers, for a recording.
    fn state(&self) -> Self::State;

    /// Goes back to what it remembered earlier.
    fn restore(&mut self, state: Self::State);
}
