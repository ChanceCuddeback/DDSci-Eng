use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    Limit, Number, Objective, Slope, Status,
    limits::{Limited, Limits, Search},
    number::{add, varying},
    sets::Set,
};
use crate::{
    Controller, Elapsed,
    real::{Real, all_finite, real},
};

/// What an [`Mpc`] should do: how the system moves, and what is good and bad.
///
/// `N` is the size of the state, `M` the number of inputs, and `C` that of the limits besides those of
/// the inputs. The functions take any [`Number`], so write them once and use them in a simulation as
/// well.
///
/// They should be smooth: no `if`, no jumps and no corners.
pub trait Task<S: Real, const N: usize, const M: usize, const C: usize = 0> {
    /// The state after one step, during which the input stays the same.
    /// [`rk4`](crate::sim::rk4) turns a differential equation into this.
    fn next<T: Number<S>>(&self, state: &SVector<T, N>, input: &SVector<T, M>) -> SVector<T, N>;

    /// How bad it is to be in a state and give an input. `step` counts from 0, which is now.
    ///
    /// Give each input some cost, even if it is tiny. Otherwise, many plans are equally good, and the
    /// solver takes long to choose one.
    fn cost<T: Number<S>>(&self, step: usize, state: &SVector<T, N>, input: &SVector<T, M>) -> T;

    /// How bad it is to end up in a state. It stands for everything after the plan, so make it larger
    /// than the cost of a step.
    fn final_cost<T: Number<S>>(&self, state: &SVector<T, N>) -> T;

    /// Which inputs are allowed. A plan never leaves this set, not even an unfinished one.
    fn allowed(&self) -> impl Set<S, M>;

    /// Other limits, such as the end of a rail. Each number must not be above 0, unless
    /// [`limit`](Self::limit) says something else.
    ///
    /// `state` is the one after the step with this `input`. `step` counts from 0, as for the cost, so the
    /// end of the plan is after the last one. The solver may break these a bit, and says so in
    /// [`Decision::excess`]. So leave some room. All numbers should be of a similar size.
    fn excess<T: Number<S>>(
        &self,
        _step: usize,
        _state: &SVector<T, N>,
        _input: &SVector<T, M>,
    ) -> SVector<T, C> {
        SVector::from_element(T::zero())
    }

    /// What number `row` of [`excess`](Self::excess) has to do.
    ///
    /// For something that only has to be 0 at the end of the plan, such as a speed, multiply it by 0 in all
    /// other steps.
    fn limit(&self, _row: usize) -> Limit {
        Limit::NotAbove
    }
}

/// What an [`Mpc`] says after a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Decision<S, const M: usize> {
    /// What to do now. It is always [allowed](Task::allowed).
    pub input: SVector<S, M>,
    /// How good the plan behind it is.
    pub status: Status,
    /// The most that the plan breaks one of the [other limits](Task::excess). 0 if it keeps them all.
    pub excess: S,
    /// How many iterations it took.
    pub iterations: u32,
}

/// What an [`Mpc`] remembers: its last plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct MpcState<S, const M: usize, const H: usize, const C: usize> {
    /// The inputs of all steps.
    inputs: SMatrix<S, M, H>,
    /// How much the other limits count.
    limits: Limits<S, C, H>,
    /// How much of a step has passed since the plan last moved on.
    passed: S,
}

/// Plans `H` steps ahead, does the first one, and plans again. (Model predictive control.)
///
/// It knows the limits in advance, so it brakes in time instead of running into them, and it finds
/// moves that no gain could, such as swinging something back first to get it up. For that, it needs a
/// model and much more computing time than an [LQR](crate::feedback::StateFeedback).
///
/// `N` is the size of the state, `M` the number of inputs, `C` that of [other limits](Task::excess),
/// and `K` how many steps the [solver](super::Panoc) learns from.
///
/// ```
/// use skeg::{Controller, Elapsed, nalgebra::{Vector1, Vector2}, real::Real};
/// use skeg::optimize::{Mpc, Number, Status, Task, sets::{Range, Set}};
///
/// /// A cart on a rail, driven by its acceleration. It should go to 0 and stop there.
/// struct Cart;
///
/// impl<S: Real> Task<S, 2, 1> for Cart {
///     fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
///         let dt = T::constant(0.1);
///         Vector2::new(x[0] + x[1] * dt + u[0] * dt * dt * T::constant(0.5), x[1] + u[0] * dt)
///     }
///     fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
///         x[0].squared() + x[1].squared() * T::constant(0.1) + u[0].squared() * T::constant(0.01)
///     }
///     fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
///         (x[0].squared() + x[1].squared()) * T::constant(10.0)
///     }
///     fn allowed(&self) -> impl Set<S, 1> {
///         Range::within(S::one()) // 1 m/s²
///     }
/// }
///
/// // Plan 20 steps of 0.1 s.
/// let mut control = Mpc::<f32, Cart, 2, 1, 20>::new(Cart, 0.1);
/// let mut state = Vector2::new(1.0, 0.0);
/// let mut time = Elapsed::START;
/// for _ in 0..60 {
///     let decision = control.step(&state, time).expect("a valid state");
///     assert!(decision.input[0].abs() <= 1.0);
///     state = Cart.next(&state, &decision.input);
///     time = Elapsed::seconds(0.1);
/// }
/// assert!(state.norm() < 0.01);
/// ```
///
/// # Time
///
/// **Solving takes a while, and it varies.** [`with_iterations`](Self::with_iterations) sets the most
/// that it may do. Measure on your chip how long one iteration takes. If a plan is ready only after a
/// good part of a step, tell it the state at which it will be ready, for instance with
/// [`Kalman::predict`](crate::kalman::Kalman::predict).
///
/// [`step`](Controller::step) computes in one go, and nothing else runs meanwhile on the same
/// executor. To let others have a turn, use [`begin`](Self::begin) and [`advance`](Self::advance).
///
/// # What it cannot do
///
/// - **It finds the best plan close to the last one,** not the best of all. A pendulum could be swung up
///   to either side, and it sticks to the one that it started with. If something moved the system far
///   away from the plan, [`suggest`](Self::suggest) a new one, such as zeros.
/// - **It does not start where all is balanced.** For a pendulum that hangs straight down, left and right
///   are equally good, so no small change helps, and it may stay there for long. [`suggest`](Self::suggest) a push.
/// - **A plan that ran out of time may break the [other limits](Task::excess).** It only keeps those of
///   the inputs for sure. Look at [`Decision::excess`], and do not rely on this for safety.
/// - **It does not know how wrong the model is.** Leave some room at all limits, and use short steps, because
///   it only notices an error at the next one. More iterations do not help against that. Try it in a
///   simulation whose parameters are 10 % off.
/// - **Long plans of unstable systems** are hard on the numbers, because a small change at first makes a
///   large one at the end. Plan about as long as the system takes to react, and not much longer.
#[derive(Clone, Copy, Debug)]
pub struct Mpc<
    S,
    P,
    const N: usize,
    const M: usize,
    const H: usize,
    const C: usize = 0,
    const K: usize = 8,
> {
    task: P,
    /// How long a step is, in seconds.
    step: S,
    search: Search<S, M, H, K>,
    memory: MpcState<S, M, H, C>,
    /// Where the plan in the making starts.
    from: Option<SVector<S, N>>,
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize, const K: usize>
    Mpc<S, P, N, M, H, C, K>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    /// `seconds` is the time that one step of the task takes. Give it states at about that rate.
    ///
    /// # Panics
    ///
    /// If `seconds` is not above 0.
    pub fn new(task: P, seconds: S) -> Self {
        assert!(
            seconds > S::zero() && FloatCore::is_finite(seconds),
            "a step must take some time"
        );
        let search = Search::new();
        Self {
            task,
            step: seconds,
            memory: Self::blank(search.weight),
            search,
            from: None,
        }
    }

    /// The most iterations for one step. It is 100 unless you change it.
    #[must_use]
    pub const fn with_iterations(mut self, most: u32) -> Self {
        self.search.iterations = most;
        self
    }

    /// When a plan is good enough: if no input could lower the cost by more than about `tolerance` for
    /// each unit that it changes. It is 0.01 unless you change it.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: S) -> Self {
        self.search.set_tolerance(tolerance);
        self
    }

    /// About the [other limits](Task::excess): by how much they may be broken, and how strict it is about
    /// them at first. It gets stricter by itself if that does not do.
    ///
    /// They are 0.01 and 1000 unless you change them. That is good if the cost of a plan is about 10 to
    /// 100. Change `weight` along with the cost. If it is too small, a plan that ran
    /// [out of time](Status::OutOfTime) breaks the limits. If it is far too large, the solver gets slow,
    /// and `f32` is not precise enough.
    #[must_use]
    pub fn with_limits(mut self, excess: S, weight: S) -> Self {
        self.search.excess = excess;
        self.search.weight = weight;
        self.memory.limits = Limits::new(weight);
        self
    }

    /// The task.
    pub const fn task(&self) -> &P {
        &self.task
    }

    /// The task, to change a target or a parameter from the next step on.
    pub const fn task_mut(&mut self) -> &mut P {
        &mut self.task
    }

    /// The planned inputs, one column for each step.
    pub const fn inputs(&self) -> &SMatrix<S, M, H> {
        &self.memory.inputs
    }

    /// Where the plan leads from a state: the state after each step.
    pub fn states(&self, from: &SVector<S, N>) -> [SVector<S, N>; H] {
        let mut state = *from;
        core::array::from_fn(|k| {
            state = self
                .task
                .next(&state, &self.memory.inputs.column(k).into_owned());
            state
        })
    }

    /// Starts to plan with these inputs instead of zeros. If there are several good ways to do
    /// something, this decides which one it finds.
    pub fn suggest(&mut self, inputs: SMatrix<S, M, H>) {
        self.memory.inputs = inputs;
    }

    /// Begins to plan from a state. Then call [`advance`](Self::advance) until there is a decision.
    ///
    /// `false` if the state or the time makes no sense, or if the model gives NaN or infinity for it.
    /// Nothing has changed then.
    pub fn begin(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> bool {
        self.from = None;
        if !(all_finite(state) && time.is_valid()) {
            return false;
        }
        let before = self.memory;
        self.move_on(time.since_last);
        if !self.start(state) {
            // The old plan leads nowhere from here. Try without one.
            self.memory = Self::blank(self.search.weight);
            if !self.start(state) {
                self.memory = before;
                return false;
            }
        }
        self.from = Some(*state);
        true
    }

    /// Does one more iteration. `None` if it needs more of them, or if nothing has [begun](Self::begin).
    pub fn advance(&mut self) -> Option<Decision<S, M>> {
        let problem = Shooting {
            task: &self.task,
            from: self.from.as_ref()?,
        };
        let outcome = self.search.advance(&problem, &mut self.memory.limits)?;
        self.from = None;
        self.memory.inputs = *self.search.best();
        Some(Decision {
            input: self.memory.inputs.column(0).into_owned(),
            status: outcome.status,
            excess: outcome.excess,
            iterations: outcome.iterations,
        })
    }

    fn start(&mut self, from: &SVector<S, N>) -> bool {
        let problem = Shooting {
            task: &self.task,
            from,
        };
        let inputs = self.memory.inputs;
        self.search.begin(&problem, &mut self.memory.limits, inputs)
    }

    /// Drops the steps of the plan that are over. The last input stays for the new ones.
    fn move_on(&mut self, seconds: S) {
        let half = real::<S>(0.5);
        let mut passed = self.memory.passed + seconds / self.step;
        if passed >= real::<S>(H as f64) {
            self.memory = Self::blank(self.search.weight);
            return;
        }
        // To the nearest step.
        while passed >= half {
            passed -= S::one();
            for k in 1..H {
                let input = self.memory.inputs.column(k).into_owned();
                self.memory.inputs.set_column(k - 1, &input);
            }
            self.memory.limits.move_on();
        }
        self.memory.passed = passed;
    }

    fn blank(weight: S) -> MpcState<S, M, H, C> {
        MpcState {
            inputs: SMatrix::zeros(),
            limits: Limits::new(weight),
            passed: S::zero(),
        }
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize, const K: usize>
    Controller for Mpc<S, P, N, M, H, C, K>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    type Scalar = S;
    type Input = SVector<S, N>;
    type Output = Decision<S, M>;
    type State = MpcState<S, M, H, C>;

    fn step(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> Option<Decision<S, M>> {
        if !self.begin(state, time) {
            return None;
        }
        loop {
            // It ends, because it only does so many iterations.
            if let Some(decision) = self.advance() {
                return Some(decision);
            }
        }
    }

    fn state(&self) -> Self::State {
        self.memory
    }

    fn restore(&mut self, state: Self::State) {
        self.from = None;
        self.memory = state;
    }
}

/// The cost of a plan as a function of its inputs only: it simulates where they lead. (This is known
/// as single shooting.)
///
/// An [`Mpc`] does all this by itself. Use it to solve a [`Task`] with a [`Panoc`](super::Panoc) of your own, or to
/// compare with another solver. It does not count the [other limits](Task::excess) then.
#[derive(Clone, Copy, Debug)]
pub struct Shooting<'a, S, P, const N: usize, const H: usize, const C: usize = 0> {
    task: &'a P,
    from: &'a SVector<S, N>,
}

impl<'a, S: Real, P, const N: usize, const H: usize, const C: usize> Shooting<'a, S, P, N, H, C> {
    /// Plans that start in the state `from`.
    pub const fn new(task: &'a P, from: &'a SVector<S, N>) -> Self {
        Self { task, from }
    }

    /// Goes through the plan. Calls `f` with each step, the state before it, and its input. Returns the
    /// cost and the last state.
    fn simulate<const M: usize>(
        &self,
        inputs: &SMatrix<S, M, H>,
        limits: Option<&Limits<S, C, H>>,
        mut f: impl FnMut(usize, &SVector<S, N>),
    ) -> (S, SVector<S, N>)
    where
        P: Task<S, N, M, C>,
    {
        let mut state = *self.from;
        let mut cost = S::zero();
        for k in 0..H {
            f(k, &state);
            let input = inputs.column(k).into_owned();
            cost += self.task.cost(k, &state, &input);
            state = self.task.next(&state, &input);
            if let Some(limits) = limits.filter(|_| C > 0) {
                let excess = self.task.excess(k, &state, &input);
                cost += limits.cost(k, &excess, |row| self.task.limit(row));
            }
        }
        (cost, state)
    }

    /// How the cost from step `k` on changes with whatever the slopes of `state` and `input` stand for.
    /// `later` says how it changes with the state after the step.
    fn slopes<const M: usize, const D: usize>(
        &self,
        k: usize,
        state: &SVector<Slope<S, D>, N>,
        input: &SVector<Slope<S, D>, M>,
        later: &SVector<S, N>,
        limits: Option<&Limits<S, C, H>>,
    ) -> SVector<S, D>
    where
        P: Task<S, N, M, C>,
    {
        let mut sum = SVector::from(self.task.cost(k, state, input).slopes);
        let next = self.task.next(state, input);
        add(&mut sum, &next, later);
        if let Some(limits) = limits.filter(|_| C > 0) {
            let excess = self.task.excess(k, &next, input);
            let values = excess.map(|over| over.value);
            let pushes = limits.pushes(k, &values, |row| self.task.limit(row));
            add(&mut sum, &excess, &pushes);
        }
        sum
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Limited<S, M, H, C>
    for Shooting<'_, S, P, N, H, C>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    fn cost(&self, inputs: &SMatrix<S, M, H>, limits: Option<&Limits<S, C, H>>) -> S {
        let (cost, state) = self.simulate(inputs, limits, |_, _| {});
        cost + self.task.final_cost(&state)
    }

    fn gradient(
        &self,
        inputs: &SMatrix<S, M, H>,
        limits: Option<&Limits<S, C, H>>,
    ) -> (S, SMatrix<S, M, H>) {
        // Forward, to know all states.
        let mut before = [SVector::<S, N>::zeros(); H];
        let (cost, state) = self.simulate(inputs, limits, |k, state| before[k] = *state);
        let end = self.task.final_cost(&varying(&state));

        // Backward, to know what each state does to the rest of the cost. (This is known as the adjoint
        // method.)
        let mut later = SVector::from(end.slopes);
        let mut gradient = SMatrix::<S, M, H>::zeros();
        for (k, before) in before.iter().enumerate().rev() {
            let input = inputs.column(k).into_owned();
            let slopes = self.slopes(k, &before.map(Into::into), &varying(&input), &later, limits);
            gradient.set_column(k, &slopes);
            later = self.slopes(k, &varying(before), &input.map(Into::into), &later, limits);
        }
        (cost + end.value, gradient)
    }

    fn project(&self, inputs: &mut SMatrix<S, M, H>) {
        let allowed = self.task.allowed();
        for mut column in inputs.column_iter_mut() {
            let mut input = column.clone_owned();
            allowed.project(&mut input);
            column.copy_from(&input);
        }
    }

    fn each_excess(&self, inputs: &SMatrix<S, M, H>, mut f: impl FnMut(usize, &SVector<S, C>)) {
        if C == 0 {
            return;
        }
        let mut state = *self.from;
        for k in 0..H {
            let input = inputs.column(k).into_owned();
            state = self.task.next(&state, &input);
            f(k, &self.task.excess(k, &state, &input));
        }
    }

    fn limit(&self, row: usize) -> Limit {
        self.task.limit(row)
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Objective<S, M, H>
    for Shooting<'_, S, P, N, H, C>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    fn cost(&self, inputs: &SMatrix<S, M, H>) -> S {
        Limited::cost(self, inputs, None)
    }

    fn gradient(&self, inputs: &SMatrix<S, M, H>) -> (S, SMatrix<S, M, H>) {
        Limited::gradient(self, inputs, None)
    }

    fn project(&self, inputs: &mut SMatrix<S, M, H>) {
        Limited::project(self, inputs);
    }
}
