use nalgebra::SMatrix;
use num_traits::float::FloatCore;

use crate::real::{Real, all_finite, real};

/// Something to minimize: a cost that depends on `M` by `H` numbers, all of them in some allowed set.
///
/// For a plan, a column has the `M` inputs of one of `H` steps. For anything else, use one column.
///
/// The cost must be smooth: no jumps, and no corners. It may have several valleys.
pub trait Objective<S: Real, const M: usize, const H: usize> {
    /// The cost of a point. Infinity or NaN is fine for a point that is too far off.
    fn cost(&self, point: &SMatrix<S, M, H>) -> S;

    /// The cost, and how it changes with each number.
    fn gradient(&self, point: &SMatrix<S, M, H>) -> (S, SMatrix<S, M, H>);

    /// Moves a point to the nearest one that is allowed. See [`Set`](crate::optimize::sets::Set).
    fn project(&self, point: &mut SMatrix<S, M, H>);
}

/// How a [`Panoc`] solver is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum Progress {
    /// Not there yet.
    Running,
    /// No small step makes it better.
    Done,
    /// The cost is infinite or NaN, or no step makes it better although the slope says so. Usually, the
    /// cost is not smooth, or the numbers are too large for the precision.
    Stuck,
}

/// Finds the lowest point of an [`Objective`] close to where it starts.
///
/// Each iteration takes a step that is safe but short, and tries a longer one that it guesses from the
/// last `K` steps. It keeps the longer one if that is clearly better. There are no matrices to invert,
/// so it needs little memory. (The method is known as PANOC, from "A Simple and Efficient Algorithm for
/// Nonlinear Model Predictive Control" by Stella, Themelis, Sopasakis and Patrinos, 2017.)
///
/// An iteration can take long if a guess was wrong. So [`advance`](Self::advance) does not do a whole one.
/// It asks the objective once, and no more, so that you know how long a call takes at most.
///
/// It has `2 K + 10` matrices of the size of a point. 5 to 10 are good for `K`.
///
/// ```
/// use skeg::{nalgebra::Vector2, optimize::{Objective, Panoc, Progress}};
///
/// /// A narrow curved valley, whose lowest point is at (1, 1).
/// struct Banana;
///
/// impl Objective<f64, 2, 1> for Banana {
///     fn cost(&self, p: &Vector2<f64>) -> f64 {
///         (1.0 - p.x).powi(2) + 100.0 * (p.y - p.x * p.x).powi(2)
///     }
///     fn gradient(&self, p: &Vector2<f64>) -> (f64, Vector2<f64>) {
///         let off = p.y - p.x * p.x;
///         (self.cost(p), Vector2::new(2.0 * (p.x - 1.0) - 400.0 * p.x * off, 200.0 * off))
///     }
///     // Only x up to 0.5 is allowed.
///     fn project(&self, p: &mut Vector2<f64>) {
///         p.x = p.x.min(0.5);
///     }
/// }
///
/// let mut solver = Panoc::<f64, 2, 1, 5>::new(1e-6);
/// solver.start(&Banana, Vector2::new(-1.0, 1.0));
/// while solver.advance(&Banana) == Progress::Running {
///     assert!(solver.iterations() < 200);
/// }
/// assert!((solver.best() - Vector2::new(0.5, 0.25)).norm() < 1e-4);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Panoc<S, const M: usize, const H: usize, const K: usize> {
    tolerance: S,
    /// Where it is, with the cost and the gradient there.
    point: SMatrix<S, M, H>,
    cost: S,
    gradient: SMatrix<S, M, H>,
    /// The safe step ends here, if its length is right. This is always an allowed point.
    safe: SMatrix<S, M, H>,
    /// From there to `point`.
    residual: SMatrix<S, M, H>,
    /// The length of a safe step, for a slope of 1.
    length: S,
    memory: Memory<S, M, H, K>,
    iterations: u32,
    phase: Phase,
    base: Base<S, M, H>,
    /// The allowed point with the least cost so far, and that cost.
    best: SMatrix<S, M, H>,
    least: S,
}

/// What it has to ask the objective next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The slope at the start.
    Start,
    /// The slope close by, to see how fast it changes.
    Nudge,
    /// Whether the safe step is as good as it should be. It has been made shorter so many times.
    Safe(u8),
    /// The slope at the end of the step that it guesses. It has been made shorter so many times.
    Long(u8),
    /// The slope at the end of the safe step, because the guesses were wrong.
    Back,
    /// Nothing any more.
    Over(Progress),
}

/// Where an iteration starts.
#[derive(Clone, Copy, Debug)]
struct Base<S, const M: usize, const H: usize> {
    point: SMatrix<S, M, H>,
    safe: SMatrix<S, M, H>,
    slope: SMatrix<S, M, H>,
    /// The step that the memory guesses.
    long: SMatrix<S, M, H>,
    /// What the merit has to get down to.
    enough: S,
}

/// How much of the longest safe step it takes.
const CAUTION: f64 = 0.95;

impl<S: Real, const M: usize, const H: usize, const K: usize> Panoc<S, M, H, K> {
    /// It is done when a step with a length of 1 for a slope of 1 changes no number by more than
    /// `tolerance`. Without limits, that is the largest slope that is left.
    ///
    /// With `f32`, do not expect much more than `1e-3` of the slopes that you start with.
    pub fn new(tolerance: S) -> Self {
        let zero = SMatrix::zeros();
        Self {
            tolerance,
            point: zero,
            cost: S::zero(),
            gradient: zero,
            safe: zero,
            residual: zero,
            length: S::one(),
            memory: Memory::new(),
            iterations: 0,
            phase: Phase::Over(Progress::Stuck),
            base: Base {
                point: zero,
                safe: zero,
                slope: zero,
                long: zero,
                enough: S::zero(),
            },
            best: zero,
            least: <S as FloatCore>::infinity(),
        }
    }

    /// Stops earlier or later from now on.
    pub const fn set_tolerance(&mut self, tolerance: S) {
        self.tolerance = tolerance;
    }

    /// Starts from a point. The closer to the best one, the faster. This does not ask for the cost yet.
    pub fn start(&mut self, objective: &impl Objective<S, M, H>, mut point: SMatrix<S, M, H>) {
        objective.project(&mut point);
        self.iterations = 0;
        self.memory.clear();
        self.point = point;
        self.safe = point;
        self.best = point;
        self.least = <S as FloatCore>::infinity();
        self.cost = <S as FloatCore>::nan();
        self.phase = Phase::Start;
    }

    /// Goes on. It asks the objective for one cost or for one gradient, and never for more.
    pub fn advance(&mut self, objective: &impl Objective<S, M, H>) -> Progress {
        self.phase = match self.phase {
            Phase::Start => {
                (self.cost, self.gradient) = objective.gradient(&self.point);
                if self.is_valid() {
                    self.least = self.cost;
                    Phase::Nudge
                } else {
                    Phase::Over(Progress::Stuck)
                }
            }
            Phase::Nudge => self.measure(objective),
            Phase::Safe(tries) => self.check(objective, tries),
            Phase::Long(tries) => self.leap(objective, tries),
            Phase::Back => self.fall_back(objective),
            Phase::Over(progress) => Phase::Over(progress),
        };
        match self.phase {
            Phase::Over(progress) => progress,
            _ => Progress::Running,
        }
    }

    /// Whether the next [`advance`](Self::advance) asks for a gradient. That takes about three times as
    /// long as a cost.
    pub(super) const fn needs_gradient(&self) -> bool {
        !matches!(self.phase, Phase::Safe(_) | Phase::Over(_))
    }

    /// How fast the slope changes close by says how long a step may be.
    fn measure(&mut self, objective: &impl Objective<S, M, H>) -> Phase {
        let size = real::<S>(1e-3);
        let nudge = self
            .gradient
            .map(|slope| if slope > S::zero() { -size } else { size });
        let (_, there) = objective.gradient(&(self.point + nudge));
        self.length =
            Self::safe_length(&nudge, &(there - self.gradient)).unwrap_or_else(|| real(1e-6));
        self.look(objective);
        self.next_iteration()
    }

    fn next_iteration(&mut self) -> Phase {
        if !self.is_valid() {
            return Phase::Over(Progress::Stuck);
        }
        if self.is_done() {
            self.best = self.safe;
            return Phase::Over(Progress::Done);
        }
        self.iterations = self.iterations.saturating_add(1);
        Phase::Safe(0)
    }

    /// Whether the step is really safe: the cost at its end must not be higher than that of a parabola
    /// which touches it here. If it is higher, the step has to be shorter.
    fn check(&mut self, objective: &impl Objective<S, M, H>, tries: u8) -> Phase {
        let rounding = self.rounding();
        let parabola = self.cost - self.gradient.dot(&self.residual)
            + self.residual.norm_squared() * real(CAUTION / 2.0) / self.length;
        // False for NaN.
        let cost = objective.cost(&self.safe);
        let is_safe = cost <= parabola + rounding;
        if !is_safe {
            if tries >= 40 {
                return Phase::Over(Progress::Stuck);
            }
            self.length *= real(0.5);
            self.memory.clear();
            self.look(objective);
            return Phase::Safe(tries + 1);
        }
        // Each step lowers the merit, but not always the cost.
        if cost <= self.least {
            self.best = self.safe;
            self.least = cost;
        }
        // The new length changes how far it still seems to go.
        if self.is_done() {
            self.best = self.safe;
            return Phase::Over(Progress::Done);
        }

        let square = self.residual.norm_squared();
        let gain = real::<S>((1.0 - CAUTION) / 4.0) / self.length * square;
        self.base.point = self.point;
        self.base.safe = self.safe;
        self.base.slope = self.gradient;
        self.base.enough = self.merit() - gain + rounding;
        match self.memory.guess(&self.residual) {
            Some(long) => {
                self.base.long = long;
                Phase::Long(0)
            }
            None => Phase::Back,
        }
    }

    /// Tries the step that it guesses, or a mix of that and the safe one.
    fn leap(&mut self, objective: &impl Objective<S, M, H>, tries: u8) -> Phase {
        let part = (0..tries).fold(S::one(), |part, _| part * real(0.5));
        let base = &self.base;
        let residual = base.point - base.safe;
        self.point = base.point - residual * (S::one() - part) + base.long * part;
        (self.cost, self.gradient) = objective.gradient(&self.point);
        self.look(objective);
        // False for NaN.
        if self.merit() <= self.base.enough {
            self.learn(&residual);
            return self.next_iteration();
        }
        if tries < 7 {
            return Phase::Long(tries + 1);
        }
        // It guesses wrong, so what it remembers is from a place that looks different.
        self.memory.clear();
        Phase::Back
    }

    /// Takes the safe step.
    fn fall_back(&mut self, objective: &impl Objective<S, M, H>) -> Phase {
        self.point = self.base.safe;
        (self.cost, self.gradient) = objective.gradient(&self.point);
        // Steps got short at a steep place, but this one may be flatter. Without this, it could crawl
        // forever.
        let step = self.base.safe - self.base.point;
        let local = Self::safe_length(&step, &(self.gradient - self.base.slope));
        let longer = local.map(|local| FloatCore::min(local, self.length * real(10.0)));
        if let Some(longer) = longer.filter(|longer| *longer > self.length * real(2.0)) {
            // Guesses are about steps of the same length, so begin again with them.
            self.length = longer;
            self.memory.clear();
            self.look(objective);
        } else {
            self.look(objective);
            self.learn(&-step);
        }
        self.next_iteration()
    }

    /// The best point so far. It is allowed, and never worse than where it started.
    pub const fn best(&self) -> &SMatrix<S, M, H> {
        &self.best
    }

    /// How far it still is from being done, to compare with the tolerance. Infinity if the cost or its
    /// slope is infinite or NaN here, or not known yet.
    pub fn remaining(&self) -> S {
        if !self.is_valid() {
            return <S as FloatCore>::infinity();
        }
        self.residual.amax() / self.length
    }

    /// How many steps it has taken since the start.
    pub const fn iterations(&self) -> u32 {
        self.iterations
    }

    /// How long a step may be where the slope changes by `change` along `step`. `None` if that is
    /// infinite or NaN.
    fn safe_length(step: &SMatrix<S, M, H>, change: &SMatrix<S, M, H>) -> Option<S> {
        let curvature = FloatCore::max(change.norm() / step.norm(), real(1e-6));
        // Check the slopes, because the comparison above turns NaN into a number.
        (all_finite(change) && FloatCore::is_finite(curvature))
            .then(|| real::<S>(CAUTION) / curvature)
    }

    fn is_valid(&self) -> bool {
        FloatCore::is_finite(self.cost) && all_finite(&self.gradient)
    }

    fn is_done(&self) -> bool {
        self.remaining() <= self.tolerance
    }

    /// Finds the safe step from here.
    fn look(&mut self, objective: &impl Objective<S, M, H>) {
        self.safe = self.point;
        // Without a slope there is nowhere to go. A limit would turn NaN into some number.
        if self.is_valid() {
            self.safe -= self.gradient * self.length;
        }
        objective.project(&mut self.safe);
        self.residual = self.point - self.safe;
    }

    /// Close to the end, the cost only changes by rounding.
    fn rounding(&self) -> S {
        <S as FloatCore>::epsilon() * real(10.0) * FloatCore::abs(self.cost)
    }

    /// What has to fall with each step. It is the cost, but without corners at the limits. (This is
    /// known as the forward-backward envelope.)
    fn merit(&self) -> S {
        self.cost - self.gradient.dot(&self.residual)
            + self.residual.norm_squared() * real(0.5) / self.length
    }

    /// Remembers what the last step did to the residual.
    fn learn(&mut self, residual: &SMatrix<S, M, H>) {
        self.memory
            .add(&(self.point - self.base.point), &(self.residual - residual));
    }
}

/// The last `K` steps and what they did to the residual, to guess a good next one. (This is known as
/// L-BFGS.)
#[derive(Clone, Copy, Debug)]
struct Memory<S, const M: usize, const H: usize, const K: usize> {
    steps: [SMatrix<S, M, H>; K],
    changes: [SMatrix<S, M, H>; K],
    /// One divided by the product of both.
    weights: [S; K],
    /// How many are in use, and where the next one goes.
    count: usize,
    next: usize,
}

impl<S: Real, const M: usize, const H: usize, const K: usize> Memory<S, M, H, K> {
    fn new() -> Self {
        Self {
            steps: [SMatrix::zeros(); K],
            changes: [SMatrix::zeros(); K],
            weights: [S::zero(); K],
            count: 0,
            next: 0,
        }
    }

    const fn clear(&mut self) {
        self.count = 0;
        self.next = 0;
    }

    fn add(&mut self, step: &SMatrix<S, M, H>, change: &SMatrix<S, M, H>) {
        let product = step.dot(change);
        let square = step.norm_squared();
        // Only steps along which the slope rises, because the guess would go uphill otherwise.
        let least = <S as FloatCore>::epsilon() * square;
        if K == 0 || !FloatCore::is_finite(product) || product <= least {
            return;
        }
        self.steps[self.next] = *step;
        self.changes[self.next] = *change;
        self.weights[self.next] = S::one() / product;
        self.next = (self.next + 1) % K;
        self.count = (self.count + 1).min(K);
    }

    /// The step that should make the residual 0.
    fn guess(&self, residual: &SMatrix<S, M, H>) -> Option<SMatrix<S, M, H>> {
        if self.count == 0 {
            return None;
        }
        // From the newest to the oldest.
        let index = |age: usize| (self.next + K - 1 - age) % K;
        let mut q = -residual;
        let mut parts = [S::zero(); K];
        for age in 0..self.count {
            let i = index(age);
            parts[i] = self.weights[i] * self.steps[i].dot(&q);
            q -= self.changes[i] * parts[i];
        }
        let newest = index(0);
        q *= S::one() / (self.weights[newest] * self.changes[newest].norm_squared());
        for age in (0..self.count).rev() {
            let i = index(age);
            let part = self.weights[i] * self.changes[i].dot(&q);
            q += self.steps[i] * (parts[i] - part);
        }
        all_finite(&q).then_some(q)
    }
}
