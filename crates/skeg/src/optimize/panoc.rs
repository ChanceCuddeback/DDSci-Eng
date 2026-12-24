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
/// It has `2 K + 6` matrices of the size of a point. 5 to 10 are good for `K`.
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
/// while solver.iterate(&Banana) == Progress::Running {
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
    /// The safe step ends here. This is always an allowed point.
    safe: SMatrix<S, M, H>,
    /// From there to `point`.
    residual: SMatrix<S, M, H>,
    /// The length of a safe step, for a slope of 1.
    length: S,
    memory: Memory<S, M, H, K>,
    iterations: u32,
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
        }
    }

    /// Stops earlier or later from now on.
    pub const fn set_tolerance(&mut self, tolerance: S) {
        self.tolerance = tolerance;
    }

    /// Starts from a point. The closer to the best one, the faster.
    pub fn start(&mut self, objective: &impl Objective<S, M, H>, mut point: SMatrix<S, M, H>) {
        objective.project(&mut point);
        self.iterations = 0;
        self.memory.clear();
        self.point = point;
        (self.cost, self.gradient) = objective.gradient(&point);

        // How fast the slope changes close by says how long a step may be.
        let size = real::<S>(1e-3);
        let nudge = self
            .gradient
            .map(|slope| if slope > S::zero() { -size } else { size });
        let (_, there) = objective.gradient(&(point + nudge));
        self.length =
            Self::safe_length(&nudge, &(there - self.gradient)).unwrap_or_else(|| real(1e-6));
        self.look(objective);
    }

    /// Takes one step. It costs about two gradients, and more if a guess was wrong.
    pub fn iterate(&mut self, objective: &impl Objective<S, M, H>) -> Progress {
        if !self.is_valid() {
            return Progress::Stuck;
        }
        if self.is_done() {
            return Progress::Done;
        }
        self.iterations = self.iterations.saturating_add(1);
        if !self.shorten(objective) {
            return Progress::Stuck;
        }
        // The new length changes how far it still seems to go.
        if self.is_done() {
            return Progress::Done;
        }

        let before = self.merit();
        let square = self.residual.norm_squared();
        let gain = real::<S>((1.0 - CAUTION) / 4.0) / self.length * square;
        // Close to the end, the cost only changes by rounding.
        let rounding = <S as FloatCore>::epsilon() * real(10.0) * FloatCore::abs(self.cost);
        let enough = before - gain + rounding;

        let (from, residual, safe) = (self.point, self.residual, self.safe);
        let slope = self.gradient;
        let long = self.memory.guess(&residual);
        let mut part = S::one();
        for _ in 0..8 {
            let Some(long) = &long else { break };
            self.point = from - residual * (S::one() - part) + long * part;
            (self.cost, self.gradient) = objective.gradient(&self.point);
            self.look(objective);
            // False for NaN.
            if self.merit() <= enough {
                self.learn(&from, &residual);
                return Progress::Running;
            }
            part *= real(0.5);
        }
        if long.is_some() {
            // It guesses wrong, so what it remembers is from a place that looks different.
            self.memory.clear();
        }
        self.point = safe;
        (self.cost, self.gradient) = objective.gradient(&safe);
        // Steps got short at a steep place, but this one may be flatter. Without this, it could crawl
        // forever.
        let local = Self::safe_length(&(safe - from), &(self.gradient - slope));
        let longer = local.map(|local| FloatCore::min(local, self.length * real(10.0)));
        if let Some(longer) = longer.filter(|longer| *longer > self.length * real(2.0)) {
            // Guesses are about steps of the same length, so begin again with them.
            self.length = longer;
            self.memory.clear();
            self.look(objective);
        } else {
            self.look(objective);
            self.learn(&from, &residual);
        }
        Progress::Running
    }

    /// The best allowed point so far.
    pub const fn best(&self) -> &SMatrix<S, M, H> {
        &self.safe
    }

    /// How far it still is from being done, to compare with the tolerance. Infinity if the cost or its
    /// slope is infinite or NaN here.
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

    /// Shortens the step until it is really safe: the cost at its end must not be higher than that of a
    /// parabola which touches it here. `false` if that never happens.
    fn shorten(&mut self, objective: &impl Objective<S, M, H>) -> bool {
        let rounding = <S as FloatCore>::epsilon() * real(10.0) * FloatCore::abs(self.cost);
        for _ in 0..40 {
            let parabola = self.cost - self.gradient.dot(&self.residual)
                + self.residual.norm_squared() * real(CAUTION / 2.0) / self.length;
            if objective.cost(&self.safe) <= parabola + rounding {
                return true;
            }
            self.length *= real(0.5);
            self.memory.clear();
            self.look(objective);
        }
        false
    }

    /// What has to fall with each step. It is the cost, but without corners at the limits. (This is
    /// known as the forward-backward envelope.)
    fn merit(&self) -> S {
        self.cost - self.gradient.dot(&self.residual)
            + self.residual.norm_squared() * real(0.5) / self.length
    }

    fn learn(&mut self, from: &SMatrix<S, M, H>, residual: &SMatrix<S, M, H>) {
        self.memory
            .add(&(self.point - from), &(self.residual - residual));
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
