//! Compares the solver with others that work in other ways. `py/optimize_reference.py` wrote down their
//! answers: IPOPT for plans, Clarabel and OSQP for convex problems, and `CasADi` for slopes. `OpEn` runs
//! right here.
#![cfg(feature = "nalgebra")]

#[path = "common/cart.rs"]
mod cart;

use std::collections::HashMap;

use cart::{SwingUp, rates};
use optimization_engine::{constraints as open, core::panoc as open_panoc};
use skeg::{
    Controller as _, Elapsed,
    kalman::Estimate,
    nalgebra::{Matrix4, SMatrix, SVector, Vector1, Vector2, Vector4},
    optimize::{
        Mhe, Mpc, Number, Objective, Observed, Panoc, Progress, Seen, Shooting, Status,
        sets::{Ball, Range, Set, Shares},
    },
    real::{Real, real},
    sim::rk4,
};

const STEPS: usize = 20;
type Plan = SMatrix<f64, 1, STEPS>;

/// The answers from Python by name.
fn answers() -> HashMap<&'static str, Vec<f64>> {
    let lines = include_str!("reference/optimize.txt").lines();
    lines
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once(" = ").unwrap();
            let values = values.split(' ').map(|value| value.parse().unwrap());
            (name, values.collect())
        })
        .collect()
}

const fn task(force: f64, rail: f64) -> SwingUp {
    SwingUp {
        step: 0.05,
        force,
        rail,
    }
}

#[test]
fn slopes_are_the_same_as_those_of_casadi() {
    let answers = answers();
    for i in 0..3 {
        let get = |what: &str| answers[format!("slopes{i}.{what}").as_str()].as_slice();
        let from = Vector4::from_column_slice(get("start"));
        let inputs = Plan::from_column_slice(get("inputs"));
        let expected = Plan::from_column_slice(get("gradient"));

        let task = task(5.0, 1.0);
        let plan = Shooting::<f64, _, 4, STEPS, 2>::new(&task, &from);
        let (cost, gradient) = plan.gradient(&inputs);
        assert!((cost / get("cost")[0] - 1.0).abs() < 1e-11, "{i}: {cost}");
        assert!((gradient - expected).norm() < 1e-9 * expected.norm(), "{i}");
        assert!((plan.cost(&inputs) - cost).abs() < 1e-12 * cost);

        // In single precision, small errors at first grow along the plan.
        let rough_from = from.cast::<f32>();
        let plan = Shooting::<f32, _, 4, STEPS, 2>::new(&task, &rough_from);
        let (_, rough) = plan.gradient(&inputs.cast());
        let off = (rough.cast::<f64>() - expected).norm() / expected.norm();
        assert!(off < 1e-3, "{i}: {off}");
    }
}

/// There are several good ways to get up, and the first guess decides which one a solver finds. The file
/// has the costs of those that IPOPT found from 82 guesses. Whatever comes out here has to be one of them.
#[test]
fn every_plan_is_one_that_ipopt_finds_as_well() {
    let answers = answers();
    let mut best = 0;
    for i in 0..6 {
        let get = |what: &str| answers[format!("plan{i}.{what}").as_str()].as_slice();
        let from = Vector4::from_column_slice(get("start"));
        let [force, rail, guess] = *get("limits") else {
            panic!("three limits")
        };
        let costs = get("costs");
        for guess in [guess, -0.3, 1.0, -1.0] {
            let task = task(force, rail);
            let mut mpc = Mpc::<f64, _, 4, 1, STEPS, 2>::new(task, 0.05)
                .with_iterations(20_000)
                .with_tolerance(1e-5)
                .with_limits(1e-4, 100.0);
            mpc.suggest(Plan::repeat(guess));
            let decision = mpc.step(&from, Elapsed::seconds(0.0)).unwrap();
            let ours = Shooting::<f64, _, 4, STEPS, 2>::new(&task, &from).cost(mpc.inputs());
            println!(
                "{i} from {guess}: {ours:.6} after {} iterations",
                decision.iterations
            );
            assert_eq!(decision.status, Status::Solved, "{decision:?}");
            // Leaving the rail by 0.1 mm saves a bit. Different ways are at least 5 % apart.
            let same = |cost: &f64| (ours / cost - 1.0).abs() < 1e-3;
            assert!(costs.iter().any(same), "{i}: {ours} is not in {costs:?}");
            best += usize::from(same(&costs[0]));

            let positions = mpc.states(&from).map(|x| x[0].abs());
            let furthest = positions.into_iter().fold(0.0, f64::max);
            assert!(furthest <= rail + 1e-4, "{i}: {furthest}");
            assert!(mpc.inputs().amax() <= force);
        }
    }
    println!("{best} of 24 are the best way");
}

/// `x'Qx/2 + q'x` for `x` in a set.
struct Quadratic<A> {
    matrix: SMatrix<f64, 8, 8>,
    vector: SVector<f64, 8>,
    allowed: A,
}

impl<A: Set<f64, 8>> Objective<f64, 8, 1> for Quadratic<A> {
    fn cost(&self, x: &SVector<f64, 8>) -> f64 {
        x.dot(&(self.matrix * x)) * 0.5 + self.vector.dot(x)
    }

    fn gradient(&self, x: &SVector<f64, 8>) -> (f64, SVector<f64, 8>) {
        (self.cost(x), self.matrix * x + self.vector)
    }

    fn project(&self, x: &mut SVector<f64, 8>) {
        self.allowed.project(x);
    }
}

/// Solves it here and with `OpEn`, and compares both with the answer from Python.
fn compare(name: &str, allowed: impl Set<f64, 8>, same: &impl open::Constraint<f64>) {
    let answers = answers();
    let get = |what: &str| answers[format!("{name}.{what}").as_str()].as_slice();
    let problem = Quadratic {
        matrix: SMatrix::from_row_slice(get("matrix")),
        vector: SVector::from_column_slice(get("vector")),
        allowed,
    };
    let best = SVector::<f64, 8>::from_column_slice(get("best"));

    let mut solver = Panoc::<f64, 8, 1, 8>::new(1e-7);
    solver.start(&problem, SVector::zeros());
    let mut progress = Progress::Running;
    while progress == Progress::Running && solver.iterations() < 2_000 {
        progress = solver.iterate(&problem);
    }
    assert_eq!(progress, Progress::Done, "{name}");
    let off = (solver.best() - best).amax();
    assert!(off < 1e-5, "{name}: {off}");

    let gradient = |x: &[f64], slopes: &mut [f64]| {
        let x = SVector::from_column_slice(x);
        slopes.copy_from_slice(problem.gradient(&x).1.as_slice());
        Ok(())
    };
    let cost = |x: &[f64], cost: &mut f64| {
        *cost = problem.cost(&SVector::from_column_slice(x));
        Ok(())
    };
    let open_problem = optimization_engine::Problem::new(same, gradient, cost);
    let mut cache = open_panoc::PANOCCache::new(8, 1e-7, 8);
    let mut x = [0.0; 8];
    let status = open_panoc::PANOCOptimizer::new(open_problem, &mut cache)
        .with_max_iter(2_000)
        .solve(&mut x)
        .unwrap();
    println!(
        "{name}: {} iterations, OpEn {}",
        solver.iterations(),
        status.iterations()
    );
    let off = (solver.best() - SVector::from(x)).amax();
    assert!(off < 1e-5, "{name}, OpEn: {off}");
    // It is the same method, so it should not need many more.
    assert!(solver.iterations() as usize <= 2 * status.iterations() + 10);
}

#[test]
fn convex_problems_have_the_answers_of_clarabel_osqp_and_open() {
    let (low, high) = (SVector::repeat(-0.5), SVector::repeat(0.7));
    compare(
        "range",
        Range::new(low, high),
        &open::Rectangle::new(Some(&[-0.5; 8]), Some(&[0.7; 8])),
    );
    let ball = Ball {
        center: SVector::repeat(0.1),
        radius: 0.8,
    };
    compare("ball", ball, &open::Ball2::new(Some(&[0.1; 8]), 0.8));
    compare("shares", Shares { total: 1.5 }, &open::Simplex::new(1.5));
}

#[test]
fn it_needs_about_as_many_steps_as_open_for_a_swing_up() {
    let from = Vector4::new(0.0, 0.0, std::f64::consts::PI, 0.0);
    let task = task(5.0, 1.0);
    let plan = Shooting::<f64, _, 4, STEPS, 2>::new(&task, &from);
    let mut solver = Panoc::<f64, 1, STEPS, 8>::new(1e-4);
    solver.start(&plan, Plan::repeat(0.3));
    while solver.iterate(&plan) == Progress::Running {
        assert!(solver.iterations() < 5_000);
    }

    let gradient = |u: &[f64], slopes: &mut [f64]| {
        let u = Plan::from_column_slice(u);
        slopes.copy_from_slice(plan.gradient(&u).1.as_slice());
        Ok(())
    };
    let cost = |u: &[f64], cost: &mut f64| {
        *cost = plan.cost(&Plan::from_column_slice(u));
        Ok(())
    };
    let bounds = open::Rectangle::new(Some(&[-5.0; STEPS]), Some(&[5.0; STEPS]));
    let problem = optimization_engine::Problem::new(&bounds, gradient, cost);
    let mut cache = open_panoc::PANOCCache::new(STEPS, 1e-4, 8);
    let mut u = [0.3; STEPS];
    let status = open_panoc::PANOCOptimizer::new(problem, &mut cache)
        .with_max_iter(5_000)
        .solve(&mut u)
        .unwrap();
    let (ours, theirs) = (plan.cost(solver.best()), status.cost_value());
    println!(
        "{} iterations to {ours:.6}, OpEn {} to {theirs:.6}",
        solver.iterations(),
        status.iterations()
    );
    // There can be several good ways. Ours must not be a worse one.
    assert!(ours <= theirs * 1.001, "{ours} and {theirs}");
    assert!(solver.iterations() as usize <= 2 * status.iterations() + 10);
}

/// The pendulum on a cart, seen by a sensor for the position and one for the angle. Chance adds to the
/// force and to the turning rate. It cannot go further than the `rail`.
struct Watched {
    rail: f64,
}

impl<S: Real> Observed<S, 4, 1, 2, 2> for Watched {
    fn next<T: Number<S>>(
        &self,
        x: &Vector4<T>,
        force: &Vector1<S>,
        push: &Vector4<T>,
        dt: S,
    ) -> Vector4<T> {
        let force = push[0] * T::constant(0.5) + force[0];
        let mut next = rk4(|x| rates::<S, T>(x, force), x, dt);
        next[3] += push[1] * T::constant(0.1);
        next
    }
    fn reading<T: Number<S>>(&self, x: &Vector4<T>) -> Vector2<T> {
        Vector2::new(x[0], x[2])
    }
    fn noise(&self) -> Vector2<S> {
        Vector2::new(real(0.005), real(0.01))
    }
    fn excess<T: Number<S>>(&self, x: &Vector4<T>) -> Vector2<T> {
        let rail = T::constant(self.rail);
        Vector2::new(x[0] - rail, -x[0] - rail)
    }
}

/// Without a mistake, with one wrong reading, and at the end of the rail.
#[test]
fn it_explains_readings_in_the_same_way_as_ipopt() {
    let answers = answers();
    for i in 0..3 {
        let get = |what: &str| answers[format!("seen{i}.{what}").as_str()].as_slice();
        let [is_wrong, rail] = *get("settings") else {
            panic!("two settings")
        };
        let spread = Vector4::new(0.2, 1.0, 0.3, 2.0);
        let start = Estimate::new(
            Vector4::new(0.1, 0.0, 0.2, 0.0),
            Matrix4::from_diagonal(&spread.component_mul(&spread)),
        );
        let mut filter = Mhe::<f64, _, 4, 1, 2, 8, 2>::new(Watched { rail }, start)
            .with_iterations(20_000)
            .with_tolerance(1e-6)
            .with_limits(1e-8, 1000.0);
        if is_wrong > 0.0 {
            filter = filter.with_outliers(2.5);
        }
        let mut iterations = vec![];
        for (k, reading) in get("readings").chunks(2).enumerate() {
            let seen = Seen {
                input: Vector1::new(get("forces")[k]),
                reading: Some(Vector2::from_column_slice(reading)),
            };
            let time = Elapsed::seconds(if k == 0 { 0.0 } else { 0.05 });
            let belief = filter.step(&seen, time).unwrap();
            assert_eq!(belief.status, Status::Solved, "{i} {k}: {belief:?}");
            iterations.push(belief.iterations);
        }
        println!("{i}: iterations {iterations:?}");
        for (ours, theirs) in filter.states().zip(get("states").chunks(4)) {
            let off = (ours - Vector4::from_column_slice(theirs)).amax();
            assert!(off < 1e-5, "{i}: {ours} instead of {theirs:?}");
        }
        assert_eq!(filter.states().count(), 8);
    }
}
