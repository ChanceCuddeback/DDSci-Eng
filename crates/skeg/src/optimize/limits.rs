use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{Objective, Panoc, Progress};
use crate::real::{Real, all_finite, real};

/// What a number has to do that a solver should keep in check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum Limit {
    /// It must not be above 0.
    #[default]
    NotAbove,
    /// It must be 0.
    Zero,
}

/// How good an answer is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Status {
    /// No small change makes it better, and it keeps all limits.
    Solved,
    /// It ran out of iterations. That is normal while something large changes. The next step goes on
    /// from there. If it happens all the time, allow more iterations or make the problem smaller.
    OutOfTime,
    /// It cannot get any better, but the limits are not kept, or the numbers got out of hand. Perhaps
    /// there is no way to keep them from here.
    Stuck,
}

/// A cost that also has limits: `C` numbers for each of `H` columns.
pub(super) trait Limited<S: Real, const M: usize, const H: usize, const C: usize> {
    /// The cost, with what the limits add to it.
    fn cost(&self, point: &SMatrix<S, M, H>, limits: Option<&Limits<S, C, H>>) -> S;

    /// The same, and how it changes with each number.
    fn gradient(
        &self,
        point: &SMatrix<S, M, H>,
        limits: Option<&Limits<S, C, H>>,
    ) -> (S, SMatrix<S, M, H>);

    /// Moves a point to the nearest one that is allowed.
    fn project(&self, point: &mut SMatrix<S, M, H>);

    /// Calls `f` with the numbers that have limits, column by column.
    fn each_excess(&self, point: &SMatrix<S, M, H>, f: impl FnMut(usize, &SVector<S, C>));

    /// What number `row` has to do.
    fn limit(&self, row: usize) -> Limit;
}

/// How much the limits count. A solver learns this from round to round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub(super) struct Limits<S, const C: usize, const H: usize> {
    /// What it would be worth to move each limit a bit.
    prices: SMatrix<S, C, H>,
    /// How strictly they count.
    weight: S,
}

impl<S: Real, const C: usize, const H: usize> Limits<S, C, H> {
    pub fn new(weight: S) -> Self {
        Self {
            prices: SMatrix::zeros(),
            weight,
        }
    }

    /// Drops the first column.
    pub fn move_on(&mut self) {
        for k in 1..H {
            let price = self.prices.column(k).into_owned();
            self.prices.set_column(k - 1, &price);
        }
    }

    /// How hard each limit pushes back in column `k`. 0 if it is far away. (This is known as the
    /// augmented Lagrangian.)
    pub fn pushes(
        &self,
        k: usize,
        excess: &SVector<S, C>,
        limit: impl Fn(usize) -> Limit,
    ) -> SVector<S, C> {
        let pushes = excess * self.weight + self.prices.column(k);
        pushes.map_with_location(|row, _, push| match limit(row) {
            Limit::NotAbove => FloatCore::max(push, S::zero()),
            Limit::Zero => push,
        })
    }

    pub fn cost(&self, k: usize, excess: &SVector<S, C>, limit: impl Fn(usize) -> Limit) -> S {
        self.pushes(k, excess, limit).norm_squared() * real(0.5) / self.weight
    }
}

/// A [`Limited`] problem with what its limits cost at present.
struct With<'a, S, P, const C: usize, const H: usize> {
    problem: &'a P,
    limits: &'a Limits<S, C, H>,
}

impl<S, P, const M: usize, const H: usize, const C: usize> Objective<S, M, H>
    for With<'_, S, P, C, H>
where
    S: Real,
    P: Limited<S, M, H, C>,
{
    fn cost(&self, point: &SMatrix<S, M, H>) -> S {
        self.problem.cost(point, Some(self.limits))
    }

    fn gradient(&self, point: &SMatrix<S, M, H>) -> (S, SMatrix<S, M, H>) {
        self.problem.gradient(point, Some(self.limits))
    }

    fn project(&self, point: &mut SMatrix<S, M, H>) {
        self.problem.project(point);
    }
}

/// Solves a [`Limited`] problem in rounds. After each, it gets stricter where a limit is not kept.
#[derive(Clone, Copy, Debug)]
pub(super) struct Search<S, const M: usize, const H: usize, const K: usize> {
    solver: Panoc<S, M, H, K>,
    /// The most iterations.
    pub iterations: u32,
    /// By how much a limit may be broken.
    pub excess: S,
    /// How strict it is at first.
    pub weight: S,
    used: u32,
    /// The most that a limit was broken after the last round.
    worst: S,
    rounds: u32,
}

/// What a [`Search`] says in the end.
#[derive(Clone, Copy, Debug)]
pub(super) struct Outcome<S> {
    pub status: Status,
    /// The most that a limit is broken.
    pub excess: S,
    pub iterations: u32,
}

/// After so many rounds of making the limits stricter, there is probably no way to keep them.
const ROUNDS: u32 = 15;

impl<S: Real, const M: usize, const H: usize, const K: usize> Search<S, M, H, K> {
    pub fn new() -> Self {
        Self {
            solver: Panoc::new(real(1e-2)),
            iterations: 100,
            excess: real(1e-2),
            weight: real(1e3),
            used: 0,
            worst: S::zero(),
            rounds: 0,
        }
    }

    pub const fn set_tolerance(&mut self, tolerance: S) {
        self.solver.set_tolerance(tolerance);
    }

    /// The best point so far. It is always allowed.
    pub const fn best(&self) -> &SMatrix<S, M, H> {
        self.solver.best()
    }

    /// Starts from a point. `false` if the cost or its slope is NaN or infinite there.
    pub fn begin<const C: usize>(
        &mut self,
        problem: &impl Limited<S, M, H, C>,
        limits: &mut Limits<S, C, H>,
        point: SMatrix<S, M, H>,
    ) -> bool {
        // It was stricter than usual if the last problem was difficult. Try with less.
        let relaxed = limits.weight * real(0.2);
        limits.weight = FloatCore::max(relaxed, self.weight);
        self.used = 0;
        self.worst = <S as FloatCore>::infinity();
        self.rounds = 0;
        self.solver.start(&With { problem, limits }, point);
        FloatCore::is_finite(self.solver.remaining())
    }

    /// Does one more iteration. `None` if it needs more of them.
    pub fn advance<const C: usize>(
        &mut self,
        problem: &impl Limited<S, M, H, C>,
        limits: &mut Limits<S, C, H>,
    ) -> Option<Outcome<S>> {
        if self.used >= self.iterations {
            return Some(self.outcome(problem, Status::OutOfTime));
        }
        self.used += 1;
        let progress = self.solver.iterate(&With { problem, limits });
        if progress == Progress::Running {
            return None;
        }

        // This round is over. See whether the limits are kept, and get stricter if not.
        let mut worst = S::zero();
        let Limits { mut prices, weight } = *limits;
        problem.each_excess(self.solver.best(), |k, excess| {
            for (row, over) in excess.iter().enumerate() {
                let price = &mut prices[(row, k)];
                let off = match problem.limit(row) {
                    // A limit that is not reached must not have a price in the end.
                    Limit::NotAbove => FloatCore::max(*over, -*price / weight),
                    Limit::Zero => *over,
                };
                worst = FloatCore::max(worst, FloatCore::abs(off));
                *price += off * weight;
            }
        });
        if worst <= self.excess {
            limits.prices = prices;
            let status = match progress {
                Progress::Stuck => Status::Stuck,
                Progress::Done | Progress::Running => Status::Solved,
            };
            return Some(self.outcome(problem, status));
        }
        self.rounds += 1;
        if self.rounds >= ROUNDS || !all_finite(&prices) {
            // What it learned about the limits is of no use for the next problem. If it kept that, it
            // would get stricter with every one until the numbers overflow.
            *limits = Limits::new(self.weight);
            return Some(self.outcome(problem, Status::Stuck));
        }
        limits.prices = prices;
        if worst > self.worst * real(0.25) {
            limits.weight *= real(5.0);
        }
        self.worst = worst;
        let point = *self.solver.best();
        self.solver.start(&With { problem, limits }, point);
        None
    }

    fn outcome<const C: usize>(
        &self,
        problem: &impl Limited<S, M, H, C>,
        status: Status,
    ) -> Outcome<S> {
        let mut most = S::zero();
        problem.each_excess(self.solver.best(), |_, excess| {
            for (row, over) in excess.iter().enumerate() {
                let over = match problem.limit(row) {
                    Limit::NotAbove => *over,
                    Limit::Zero => FloatCore::abs(*over),
                };
                most = FloatCore::max(most, over);
            }
        });
        Outcome {
            status,
            excess: most,
            iterations: self.used,
        }
    }
}
