use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{Number, Objective, Panoc, Progress, Slope, sets::Set};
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

    /// Other limits, such as the end of a rail. Each number must not be above 0.
    ///
    /// `state` is the one after the step with this `input`. The solver may break these a bit, and says so
    /// in [`Decision::excess`]. So leave some room. All numbers should be of a similar size.
    fn excess<T: Number<S>>(
        &self,
        _state: &SVector<T, N>,
        _input: &SVector<T, M>,
    ) -> SVector<T, C> {
        SVector::from_element(T::zero())
    }
}

/// How good a [`Decision`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Status {
    /// No small change makes the plan better, and it keeps all limits.
    Solved,
    /// It ran out of iterations. That is normal while something large changes. The next step goes on
    /// from there. If it happens all the time, allow more iterations or plan fewer steps.
    OutOfTime,
    /// It cannot get any better, but the limits are not kept, or the numbers got out of hand. Perhaps
    /// there is no way to keep them from here.
    Stuck,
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
    /// What it would be worth to move each limit a bit.
    prices: SMatrix<S, C, H>,
    /// How strictly the limits count.
    weight: S,
    /// How much of a step has passed since the plan last moved on.
    passed: S,
}

impl<S: Real, const M: usize, const H: usize, const C: usize> MpcState<S, M, H, C> {
    /// What the other limits cost, if there are any.
    fn limits(&self) -> Option<Limits<'_, S, H, C>> {
        (C > 0).then_some(Limits {
            prices: &self.prices,
            weight: self.weight,
        })
    }
}

/// Plans `H` steps ahead, does the first one, and plans again. (Model predictive control.)
///
/// It knows the limits in advance, so it brakes in time instead of running into them, and it finds
/// moves that no gain could, such as swinging something back first to get it up. For that, it needs a
/// model and much more computing time than an [LQR](crate::feedback::StateFeedback).
///
/// `N` is the size of the state, `M` the number of inputs, `C` that of [other limits](Task::excess),
/// and `K` how many steps the [solver](Panoc) learns from.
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
    solver: Panoc<S, M, H, K>,
    settings: Settings<S>,
    memory: MpcState<S, M, H, C>,
    /// While it is solving.
    run: Option<Run<S, N>>,
}

#[derive(Clone, Copy, Debug)]
struct Settings<S> {
    /// How long a step is, in seconds.
    step: S,
    iterations: u32,
    excess: S,
    weight: S,
}

/// A plan in the making.
#[derive(Clone, Copy, Debug)]
struct Run<S, const N: usize> {
    from: SVector<S, N>,
    used: u32,
    /// The most that a limit was broken after the last round.
    worst: S,
    rounds: u32,
}

/// After so many rounds of making the limits stricter, there is probably no way to keep them.
const ROUNDS: u32 = 15;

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
        let settings = Settings {
            step: seconds,
            iterations: 100,
            excess: real(1e-2),
            weight: real(1e3),
        };
        Self {
            task,
            solver: Panoc::new(real(1e-2)),
            settings,
            memory: Self::blank(&settings),
            run: None,
        }
    }

    /// The most iterations for one step. It is 100 unless you change it.
    #[must_use]
    pub const fn with_iterations(mut self, most: u32) -> Self {
        self.settings.iterations = most;
        self
    }

    /// When a plan is good enough: if no input could lower the cost by more than about `tolerance` for
    /// each unit that it changes. It is 0.01 unless you change it.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: S) -> Self {
        self.solver.set_tolerance(tolerance);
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
    pub const fn with_limits(mut self, excess: S, weight: S) -> Self {
        self.settings.excess = excess;
        self.settings.weight = weight;
        self.memory.weight = weight;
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
        self.run = None;
        if !(all_finite(state) && time.is_valid()) {
            return false;
        }
        let before = self.memory;
        self.move_on(time.since_last);
        // It was stricter than usual if the last plan was difficult. Try with less.
        let relaxed = self.memory.weight * real(0.2);
        self.memory.weight = FloatCore::max(relaxed, self.settings.weight);

        self.start(state, self.memory.inputs);
        if !FloatCore::is_finite(self.solver.remaining()) {
            // The old plan leads nowhere from here. Try without one.
            self.memory = Self::blank(&self.settings);
            self.start(state, self.memory.inputs);
        }
        if !FloatCore::is_finite(self.solver.remaining()) {
            self.memory = before;
            return false;
        }
        self.run = Some(Run {
            from: *state,
            used: 0,
            worst: <S as FloatCore>::infinity(),
            rounds: 0,
        });
        true
    }

    /// Does one more iteration. `None` if it needs more of them, or if nothing has [begun](Self::begin).
    pub fn advance(&mut self) -> Option<Decision<S, M>> {
        let mut run = self.run.take()?;
        if run.used >= self.settings.iterations {
            return Some(self.decide(&run, Status::OutOfTime));
        }
        run.used += 1;
        let problem = Shooting {
            task: &self.task,
            from: &run.from,
            limits: self.memory.limits(),
        };
        let progress = self.solver.iterate(&problem);
        if progress == Progress::Running {
            self.run = Some(run);
            return None;
        }

        // This round is over. See whether the limits are kept, and get stricter if not.
        let mut worst = S::zero();
        let MpcState {
            mut prices, weight, ..
        } = self.memory;
        problem.each_excess(self.solver.best(), |k, excess| {
            for (price, over) in prices.column_mut(k).iter_mut().zip(excess.iter()) {
                // A limit that is not reached must not have a price in the end.
                let slack = -*price / weight;
                worst = FloatCore::max(worst, FloatCore::abs(FloatCore::max(*over, slack)));
                *price = FloatCore::max(*price + *over * weight, S::zero());
            }
        });
        if worst <= self.settings.excess {
            self.memory.prices = prices;
            let status = match progress {
                Progress::Stuck => Status::Stuck,
                Progress::Done | Progress::Running => Status::Solved,
            };
            return Some(self.decide(&run, status));
        }
        run.rounds += 1;
        if run.rounds >= ROUNDS || !all_finite(&prices) {
            let decision = self.decide(&run, Status::Stuck);
            // What it learned about the limits is of no use for the next plan. If it kept that, it would
            // get stricter with every plan until the numbers overflow.
            self.memory.prices = SMatrix::zeros();
            self.memory.weight = self.settings.weight;
            return Some(decision);
        }
        self.memory.prices = prices;
        if worst > run.worst * real(0.25) {
            self.memory.weight *= real(5.0);
        }
        run.worst = worst;
        let inputs = *self.solver.best();
        self.start(&run.from, inputs);
        self.run = Some(run);
        None
    }

    fn start(&mut self, from: &SVector<S, N>, inputs: SMatrix<S, M, H>) {
        let problem = Shooting {
            task: &self.task,
            from,
            limits: self.memory.limits(),
        };
        self.solver.start(&problem, inputs);
    }

    fn decide(&mut self, run: &Run<S, N>, status: Status) -> Decision<S, M> {
        self.memory.inputs = *self.solver.best();
        let problem = Shooting {
            task: &self.task,
            from: &run.from,
            limits: self.memory.limits(),
        };
        let mut excess = S::zero();
        problem.each_excess(&self.memory.inputs, |_, over| {
            for over in over.iter() {
                excess = FloatCore::max(excess, *over);
            }
        });
        Decision {
            input: self.memory.inputs.column(0).into_owned(),
            status,
            excess,
            iterations: run.used,
        }
    }

    /// Drops the steps of the plan that are over. The last input stays for the new ones.
    fn move_on(&mut self, seconds: S) {
        let half = real::<S>(0.5);
        let mut passed = self.memory.passed + seconds / self.settings.step;
        if passed >= real::<S>(H as f64) {
            self.memory = Self::blank(&self.settings);
            return;
        }
        // To the nearest step.
        while passed >= half {
            passed -= S::one();
            for k in 1..H {
                let input = self.memory.inputs.column(k).into_owned();
                self.memory.inputs.set_column(k - 1, &input);
                let price = self.memory.prices.column(k).into_owned();
                self.memory.prices.set_column(k - 1, &price);
            }
        }
        self.memory.passed = passed;
    }

    fn blank(settings: &Settings<S>) -> MpcState<S, M, H, C> {
        MpcState {
            inputs: SMatrix::zeros(),
            prices: SMatrix::zeros(),
            weight: settings.weight,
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
        self.run = None;
        self.memory = state;
    }
}

/// The cost of a plan as a function of its inputs only: it simulates where they lead. (This is known
/// as single shooting.)
///
/// An [`Mpc`] does all this by itself. Use it to solve a [`Task`] with a [`Panoc`] of your own, or to
/// compare with another solver. It does not count the [other limits](Task::excess) then.
#[derive(Clone, Copy, Debug)]
pub struct Shooting<'a, S, P, const N: usize, const H: usize, const C: usize = 0> {
    task: &'a P,
    from: &'a SVector<S, N>,
    limits: Option<Limits<'a, S, H, C>>,
}

/// What the other limits cost.
#[derive(Clone, Copy, Debug)]
struct Limits<'a, S, const H: usize, const C: usize> {
    prices: &'a SMatrix<S, C, H>,
    weight: S,
}

impl<'a, S: Real, P, const N: usize, const H: usize, const C: usize> Shooting<'a, S, P, N, H, C> {
    /// Plans that start in the state `from`.
    pub const fn new(task: &'a P, from: &'a SVector<S, N>) -> Self {
        Self {
            task,
            from,
            limits: None,
        }
    }
}

impl<S: Real, const H: usize, const C: usize> Limits<'_, S, H, C> {
    /// How hard each limit pushes back after step `k`. 0 if it is far away. (This is known as the
    /// augmented Lagrangian.)
    fn pushes(&self, k: usize, excess: &SVector<S, C>) -> SVector<S, C> {
        (excess * self.weight + self.prices.column(k)).map(|push| FloatCore::max(push, S::zero()))
    }

    fn cost(&self, k: usize, excess: &SVector<S, C>) -> S {
        self.pushes(k, excess).norm_squared() * real(0.5) / self.weight
    }
}

impl<S: Real, P, const N: usize, const H: usize, const C: usize> Shooting<'_, S, P, N, H, C> {
    /// Calls `f` with the excess after each step.
    fn each_excess<const M: usize>(
        &self,
        inputs: &SMatrix<S, M, H>,
        mut f: impl FnMut(usize, &SVector<S, C>),
    ) where
        P: Task<S, N, M, C>,
    {
        if C == 0 {
            return;
        }
        let mut state = *self.from;
        for k in 0..H {
            let input = inputs.column(k).into_owned();
            state = self.task.next(&state, &input);
            f(k, &self.task.excess(&state, &input));
        }
    }

    /// How the cost from step `k` on changes with whatever the slopes of `state` and `input` stand for.
    /// `later` says how it changes with the state after the step.
    fn slopes<const M: usize, const D: usize>(
        &self,
        k: usize,
        state: &SVector<Slope<S, D>, N>,
        input: &SVector<Slope<S, D>, M>,
        later: &SVector<S, N>,
    ) -> SVector<S, D>
    where
        P: Task<S, N, M, C>,
    {
        let mut sum = SVector::from(self.task.cost(k, state, input).slopes);
        let next = self.task.next(state, input);
        for (next, weight) in next.iter().zip(later.iter()) {
            sum += SVector::from(next.slopes) * *weight;
        }
        if let Some(limits) = &self.limits {
            let excess = self.task.excess(&next, input);
            let pushes = limits.pushes(k, &excess.map(|over| over.value));
            for (over, push) in excess.iter().zip(pushes.iter()) {
                sum += SVector::from(over.slopes) * *push;
            }
        }
        sum
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Objective<S, M, H>
    for Shooting<'_, S, P, N, H, C>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    fn cost(&self, inputs: &SMatrix<S, M, H>) -> S {
        let mut state = *self.from;
        let mut cost = S::zero();
        for k in 0..H {
            let input = inputs.column(k).into_owned();
            cost += self.task.cost(k, &state, &input);
            state = self.task.next(&state, &input);
            if let Some(limits) = &self.limits {
                cost += limits.cost(k, &self.task.excess(&state, &input));
            }
        }
        cost + self.task.final_cost(&state)
    }

    fn gradient(&self, inputs: &SMatrix<S, M, H>) -> (S, SMatrix<S, M, H>) {
        // Forward, to know all states.
        let mut before = [SVector::<S, N>::zeros(); H];
        let mut state = *self.from;
        let mut cost = S::zero();
        for (k, before) in before.iter_mut().enumerate() {
            *before = state;
            let input = inputs.column(k).into_owned();
            cost += self.task.cost(k, &state, &input);
            state = self.task.next(&state, &input);
            if let Some(limits) = &self.limits {
                cost += limits.cost(k, &self.task.excess(&state, &input));
            }
        }
        let end = self.task.final_cost(&varying(&state));
        cost += end.value;

        // Backward, to know what each state does to the rest of the cost. (This is known as the adjoint
        // method.)
        let mut later = SVector::from(end.slopes);
        let mut gradient = SMatrix::<S, M, H>::zeros();
        for (k, before) in before.iter().enumerate().rev() {
            let input = inputs.column(k).into_owned();
            let slopes = self.slopes(k, &before.map(Into::into), &varying(&input), &later);
            gradient.set_column(k, &slopes);
            later = self.slopes(k, &varying(before), &input.map(Into::into), &later);
        }
        (cost, gradient)
    }

    fn project(&self, inputs: &mut SMatrix<S, M, H>) {
        let allowed = self.task.allowed();
        for mut column in inputs.column_iter_mut() {
            let mut input = column.clone_owned();
            allowed.project(&mut input);
            column.copy_from(&input);
        }
    }
}

/// Numbers that know how things change with each of them.
fn varying<S: Real, const D: usize>(values: &SVector<S, D>) -> SVector<Slope<S, D>, D> {
    SVector::from(Slope::inputs((*values).into()))
}
