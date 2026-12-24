//! The solver against formulas, and swinging up a pendulum in a simulated world.
#![cfg(feature = "nalgebra")]

#[path = "common/cart.rs"]
mod cart;

use cart::{SwingUp, rates};
use skeg::{
    Controller, Elapsed,
    nalgebra::{SMatrix, Vector1, Vector2, Vector3, Vector4, try_convert},
    optimize::{
        Mpc, Number, Objective, Panoc, Progress, Shooting, Slope, Status, Task,
        sets::{Ball, Everything, Range, Set, Shares},
    },
    real::{Real, real},
    sim::rk4,
};

/// No time has passed yet.
const START: Elapsed<f64> = Elapsed {
    since_last: 0.0,
    give_or_take: 0.0,
};

/// Every function against its derivative from a table.
#[test]
fn slopes_follow_the_rules_of_calculus() {
    let at = 0.7_f64;
    let [x] = Slope::inputs([at]);
    let three = Slope::constant(3.0);
    let cases = [
        ("neg", -x, -at, -1.0),
        ("add", x + x, 1.4, 2.0),
        ("sub", three - x, 2.3, -1.0),
        ("mul", x * x * x, at.powi(3), 3.0 * at * at),
        ("div", three / x, 3.0 / at, -3.0 / (at * at)),
        ("scale", (x * 4.0 + 1.0 - 0.5) / 2.0, 1.65, 2.0),
        ("squared", x.squared(), at * at, 2.0 * at),
        ("sin", x.sin(), at.sin(), at.cos()),
        ("cos", x.cos(), at.cos(), -at.sin()),
        ("exp", (x * 2.0).exp(), 1.4_f64.exp(), 2.0 * 1.4_f64.exp()),
        ("ln", x.ln(), at.ln(), 1.0 / at),
        ("sqrt", x.sqrt(), at.sqrt(), 0.5 / at.sqrt()),
        ("tanh", x.tanh(), at.tanh(), 1.0 / at.cosh().powi(2)),
        // The angle of (3, x), and that of (x, 3).
        (
            "atan2 y",
            x.atan2(three),
            (at / 3.0).atan(),
            3.0 / (9.0 + at * at),
        ),
        (
            "atan2 x",
            three.atan2(x),
            3.0_f64.atan2(at),
            -3.0 / (9.0 + at * at),
        ),
    ];
    for (name, slope, value, factor) in cases {
        assert!((slope.value() - value).abs() < 1e-14, "{name}: {slope:?}");
        assert!(
            (slope.slopes[0] - factor).abs() < 1e-14,
            "{name}: {slope:?} but {factor}"
        );
    }
    let mut sum = x;
    sum += x;
    sum -= three;
    sum *= x;
    sum /= three;
    // (2 x - 3) x / 3
    assert!((sum.slopes[0] - (4.0 * at - 3.0) / 3.0).abs() < 1e-14);
}

/// In single precision, the sine is our own.
#[test]
fn sine_and_cosine_are_right_to_the_last_digit() {
    let mut worst = 0.0_f64;
    for i in -400_000..=400_000_i32 {
        // Up to 1000, where it changes to another way, and a bit beyond.
        let x = i as f32 * 0.002_513;
        let (sin, cos) = Number::<f32>::sin_cos(x);
        let (right_sin, right_cos) = f64::from(x).sin_cos();
        worst = worst
            .max((f64::from(sin) - right_sin).abs())
            .max((f64::from(cos) - right_cos).abs());
        // Relative to the sine close to 0, where it matters most.
        if x.abs() < 0.1 {
            assert!((f64::from(sin) - right_sin).abs() <= 1e-7 * right_sin.abs());
        }
    }
    println!("off by {worst:e}");
    assert!(worst < 1e-7, "{worst:e}");
    for x in [f32::NAN, f32::INFINITY] {
        assert!(Number::<f32>::sin_cos(x).0.is_nan());
    }
    assert_eq!(Number::<f64>::sin_cos(0.7), 0.7_f64.sin_cos());
}

/// The nearest point of a convex set is the one from which no other point of the set lies in the
/// direction of the original one.
#[test]
fn sets_find_the_nearest_point() {
    fn check(set: &impl Set<f64, 3>, inside: impl Fn(&Vector3<f64>) -> bool) {
        let points = || {
            (0..500_i32).map(|i| {
                let wave = |f: f64| 4.0 * (f64::from(i) * f + f).sin();
                Vector3::new(wave(1.3), wave(2.9), wave(0.7))
            })
        };
        for point in points() {
            let mut nearest = point;
            set.project(&mut nearest);
            assert!(inside(&nearest), "{point} became {nearest}");
            let mut again = nearest;
            set.project(&mut again);
            assert!((again - nearest).norm() < 1e-12, "it moved again");
            for mut other in points().step_by(7) {
                set.project(&mut other);
                assert!((point - nearest).dot(&(other - nearest)) < 1e-9);
            }
        }
    }
    check(&Everything, |_| true);
    let range = Range::new(
        Vector3::new(-1.0, 0.5, f64::NEG_INFINITY),
        Vector3::new(1.0, 0.5, 2.0),
    );
    check(&range, |x| {
        x[0].abs() <= 1.0 && (x[1] - 0.5).abs() < 1e-15 && x[2] <= 2.0
    });
    let center = Vector3::new(1.0, 0.0, -1.0);
    let ball = Ball {
        center,
        radius: 1.5,
    };
    check(&ball, |x| (x - center).norm() <= 1.5 + 1e-12);
    check(&Shares { total: 2.0 }, |x| {
        x.min() >= 0.0 && (x.sum() - 2.0).abs() < 1e-12
    });
}

#[test]
#[should_panic(expected = "a lower limit must not be above the upper one")]
fn a_range_the_wrong_way_round_is_refused() {
    let _ = Range::<f32, 1>::within(-1.0);
}

/// Pushes a mass, with a target that it can reach exactly. Without limits, the best plan is a formula.
#[derive(Clone, Copy)]
struct Push {
    target: f64,
}

impl<S: Real> Task<S, 1, 1> for Push {
    fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
        x + u
    }
    fn cost<T: Number<S>>(&self, _: usize, _: &Vector1<T>, u: &Vector1<T>) -> T {
        u[0].squared()
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
        (x[0] - T::constant(self.target)).squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Everything
    }
}

/// `H u² + (H u - t)²` is lowest at `u = t / (H + 1)`.
#[test]
fn a_plan_matches_the_formula() {
    let mut mpc = Mpc::<f64, _, 1, 1, 4>::new(Push { target: 1.0 }, 1.0).with_tolerance(1e-9);
    let plan = mpc.step(&Vector1::new(0.0), START).unwrap();
    assert_eq!(plan.status, Status::Solved);
    for input in mpc.inputs() {
        assert!((input - 0.2).abs() < 1e-8, "{}", mpc.inputs());
    }
    let ends: Vec<f64> = mpc
        .states(&Vector1::new(0.0))
        .iter()
        .map(|x| x[0])
        .collect();
    for (end, expected) in ends.iter().zip([0.2, 0.4, 0.6, 0.8]) {
        assert!((end - expected).abs() < 1e-7, "{ends:?}");
    }
    // The target can move.
    mpc.task_mut().target = -5.0;
    let plan = mpc.step(&Vector1::new(0.0), Elapsed::seconds(0.0)).unwrap();
    assert!((plan.input[0] + 1.0).abs() < 1e-8, "{plan:?}");
}

/// The same, but there is a wall that it must not pass.
struct Wall(f64);

impl<S: Real> Task<S, 1, 1, 1> for Wall {
    fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
        x + u
    }
    fn cost<T: Number<S>>(&self, _: usize, _: &Vector1<T>, u: &Vector1<T>) -> T {
        u[0].squared()
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
        (x[0] - T::one()).squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Everything
    }
    fn excess<T: Number<S>>(&self, _: usize, x: &Vector1<T>, _: &Vector1<T>) -> Vector1<T> {
        Vector1::new(x[0] - T::constant(self.0))
    }
}

/// Up to the wall in equal steps. And without it, as in the formula above.
#[test]
fn a_limit_only_pushes_while_it_is_in_the_way() {
    // Not strict at first, so that the prices have to do the work.
    let mut mpc = Mpc::<f64, _, 1, 1, 4, 1>::new(Wall(0.5), 1.0)
        .with_tolerance(1e-9)
        .with_limits(1e-7, 1.0);
    let at_wall = mpc.step(&Vector1::new(0.0), START).unwrap();
    assert_eq!(at_wall.status, Status::Solved);
    assert!((at_wall.input[0] - 0.125).abs() < 1e-6, "{at_wall:?}");
    // It wants to end at 0.8, so the wall is now just out of the way.
    *mpc.task_mut() = Wall(0.8005);
    let free = mpc.step(&Vector1::new(0.0), START).unwrap();
    assert_eq!(free.status, Status::Solved);
    assert!((free.input[0] - 0.2).abs() < 1e-6, "{free:?}");
}

const DT: f64 = 0.05;

/// Swings up for 8 s in a world that computes more finely than the plan. Returns the last state and the
/// furthest position.
fn swing_up<S: Real>(iterations: u32, mut world: Vector4<f64>) -> (Vector4<f64>, f64) {
    let mut control =
        Mpc::<S, _, 4, 1, 20, 2>::new(task(3.0, 0.4), real(DT)).with_iterations(iterations);
    let mut furthest = 0.0_f64;
    let mut time = 0.0;
    for _ in 0..160 {
        let decision = control
            .step(&world.map(real::<S>), Elapsed::seconds(real(time)))
            .expect("a valid state");
        time = DT;
        let push: f64 = try_convert(decision.input[0]).unwrap();
        assert!(push.abs() <= 3.0, "{decision:?}");
        assert!(decision.iterations <= iterations);
        for _ in 0..10 {
            world = rk4(|x| rates::<f64, f64>(x, push), &world, DT / 10.0);
            furthest = furthest.max(world[0].abs());
        }
    }
    (world, furthest)
}

fn task(force: f64, rail: f64) -> SwingUp {
    SwingUp {
        step: DT,
        force,
        rail,
    }
}

/// It hangs and swings a bit at first. 3 N is too weak to pull it up in one go. (Holding it at 45° takes
/// 5.9 N.)
#[test]
fn it_swings_up_a_pendulum_on_a_short_rail() {
    fn check<S: Real>(iterations: u32, most: f64) {
        for angle in [2.4, 2.7, 3.0, 3.3, 3.6, 3.9] {
            let (end, furthest) = swing_up::<S>(iterations, Vector4::new(0.0, 0.0, angle, 0.0));
            let turns = (end[2] / core::f64::consts::TAU).round();
            let off = end[2] - turns * core::f64::consts::TAU;
            println!(
                "{iterations} from {angle}: {off:.4} rad off at {:.4} m, at most {furthest:.3} m",
                end[0]
            );
            assert!(off.abs() < 0.05 && end[0].abs() < 0.05, "{end}");
            assert!(furthest < most, "it left the rail: {furthest}");
        }
    }
    check::<f64>(100, 0.42);
    check::<f32>(100, 0.42);
    // It gets up with much less as well, but then it cannot always keep to the rail.
    check::<f32>(10, 1.0);
}

#[test]
fn the_last_plan_saves_work() {
    let state = Vector4::new(0.1, 0.0, 0.3, 0.0);
    let new = || Mpc::<f64, _, 4, 1, 20, 2>::new(task(5.0, 1.0), DT).with_iterations(1000);
    let mut warm = new();
    let first = warm.step(&state, START).unwrap();
    // The state that the plan leads to.
    let state = Task::<f64, 4, 1, 2>::next(warm.task(), &state, &first.input);
    let after_warm = warm.step(&state, Elapsed::seconds(DT)).unwrap().iterations;
    let mut cold = new();
    let after_cold = cold.step(&state, START).unwrap().iterations;
    println!("{after_warm} instead of {after_cold}");
    assert!(after_warm * 2 < after_cold);
    // The inputs may differ a bit where that hardly matters, but both plans are equally good.
    let cost = |mpc: &Mpc<f64, _, 4, 1, 20, 2>| {
        Shooting::<f64, _, 4, 20, 2>::new(mpc.task(), &state).cost(mpc.inputs())
    };
    assert!((cost(&warm) / cost(&cold) - 1.0).abs() < 1e-3);
}

/// A cart that cannot brake in time.
#[test]
fn it_says_so_if_a_limit_cannot_be_kept() {
    let mut control = Mpc::<f64, _, 4, 1, 20, 2>::new(task(1.0, 0.1), DT).with_iterations(100_000);
    let fast = Vector4::new(0.0, 3.0, 0.0, 0.0);
    let decision = control.step(&fast, START).unwrap();
    assert_eq!(decision.status, Status::Stuck, "{decision:?}");
    // 3 m/s for 1 s, less what 1 N takes off.
    assert!(decision.excess > 1.5, "{decision:?}");
    assert!((decision.input[0] + 1.0).abs() < 1e-6, "it should brake");

    // It recovers as soon as there is a way again.
    let calm = control
        .step(&Vector4::zeros(), Elapsed::seconds(DT))
        .unwrap();
    assert_eq!(calm.status, Status::Solved, "{calm:?}");
    assert!(calm.excess <= 0.01, "{calm:?}");
    // And with a new plan, it sees that there is nothing to do.
    control.suggest(SMatrix::zeros());
    let calm = control
        .step(&Vector4::zeros(), Elapsed::seconds(DT))
        .unwrap();
    assert!(calm.input[0].abs() < 1e-3, "{calm:?}");
}

/// It must not get stricter forever, or the numbers overflow.
#[test]
fn a_limit_can_stay_impossible_for_long() {
    let mut control = Mpc::<f32, _, 4, 1, 20, 2>::new(task(1.0, 0.1), DT as f32);
    let far = Vector4::new(3.0, 0.0, 0.0, 0.0);
    for _ in 0..200 {
        let decision = control.step(&far, Elapsed::seconds(DT as f32)).unwrap();
        assert_ne!(decision.status, Status::Solved);
        assert!((2.0..4.0).contains(&decision.excess), "{decision:?}");
    }
    control.suggest(SMatrix::zeros());
    let calm = control
        .step(&Vector4::zeros(), Elapsed::seconds(DT as f32))
        .unwrap();
    assert_eq!(calm.status, Status::Solved, "{calm:?}");
    assert!(calm.input[0].abs() < 0.01, "{calm:?}");
}

#[test]
fn running_out_of_iterations_is_no_secret() {
    let mut control = Mpc::<f64, _, 4, 1, 20, 2>::new(task(3.0, 0.4), DT).with_iterations(5);
    let decision = control
        .step(&Vector4::new(0.0, 0.0, 3.0, 0.0), START)
        .unwrap();
    assert_eq!(
        (decision.status, decision.iterations),
        (Status::OutOfTime, 5)
    );
}

#[test]
fn nonsense_changes_nothing() {
    let mut control = Mpc::<f64, _, 4, 1, 20, 2>::new(task(3.0, 0.4), DT);
    let state = Vector4::new(0.0, 0.0, 0.2, 0.0);
    control.step(&state, START).unwrap();
    let before = control.state();
    let broken = Vector4::new(0.0, f64::NAN, 0.0, 0.0);
    assert_eq!(control.step(&broken, Elapsed::seconds(DT)), None);
    assert_eq!(control.step(&state, Elapsed::seconds(-1.0)), None);
    assert_eq!(control.step(&state, Elapsed::seconds(f64::NAN)), None);
    assert_eq!(control.state(), before);
    assert_eq!(control.advance(), None, "nothing has begun");
}

/// Its model divides by zero in one place.
struct Hole;

impl<S: Real> Task<S, 1, 1> for Hole {
    fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
        x + u
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector1<T>, u: &Vector1<T>) -> T {
        // One, but not at 0.
        T::one() / x[0] * x[0] + u[0].squared()
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
        x[0].squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(S::one())
    }
}

/// A limit must not turn NaN into a command at full power.
#[test]
fn a_model_that_gives_nan_gives_no_command() {
    let mut control = Mpc::<f64, _, 1, 1, 3>::new(Hole, 1.0);
    assert!(control.step(&Vector1::new(0.5), START).is_some());
    let before = control.state();
    let time = Elapsed::seconds(1.0);
    assert_eq!(control.step(&Vector1::new(0.0), time), None);
    assert_eq!(control.state(), before);
}

/// The lowest point is at 2, but the slope is NaN from 1 on.
struct Cliff;

impl Objective<f64, 1, 1> for Cliff {
    fn cost(&self, x: &Vector1<f64>) -> f64 {
        (x[0] - 2.0).powi(2) / 2.0
    }
    fn gradient(&self, x: &Vector1<f64>) -> (f64, Vector1<f64>) {
        let slope = if x[0] < 1.0 { x[0] - 2.0 } else { f64::NAN };
        (self.cost(x), Vector1::new(slope))
    }
    fn project(&self, x: &mut Vector1<f64>) {
        Range::within(5.0).project(x);
    }
}

#[test]
fn the_solver_stops_at_nan() {
    let mut solver = Panoc::<f64, 1, 1, 3>::new(1e-6);
    solver.start(&Cliff, Vector1::new(0.0));
    let mut progress = Progress::Running;
    while progress == Progress::Running {
        assert!(solver.iterations() < 100);
        progress = solver.iterate(&Cliff);
    }
    assert_eq!(progress, Progress::Stuck);
    // The last point that was fine, and not the limit, which NaN turns into.
    assert!((1.0..2.1).contains(&solver.best()[0]), "{}", solver.best());
    assert!(solver.remaining().is_infinite());
}

/// Very steep up to 0, and flat from there to the lowest point at 100.
struct Slide;

impl Objective<f64, 1, 1> for Slide {
    fn cost(&self, x: &Vector1<f64>) -> f64 {
        let x = x[0];
        5e5 * x.min(0.0).powi(2) + 0.5 * (x / 100.0 - 1.0).powi(2)
    }
    fn gradient(&self, x: &Vector1<f64>) -> (f64, Vector1<f64>) {
        let slope = 1e6 * x[0].min(0.0) + (x[0] / 100.0 - 1.0) / 100.0;
        (self.cost(x), Vector1::new(slope))
    }
    fn project(&self, _: &mut Vector1<f64>) {}
}

/// Short steps are only right for the steep part. It would take millions of them for the flat one.
#[test]
fn steps_get_longer_again_where_it_is_flat() {
    // Without memory (`K` is 0), so that no guess helps.
    let mut solver = Panoc::<f64, 1, 1, 0>::new(1e-9);
    solver.start(&Slide, Vector1::new(-1.0));
    while solver.iterate(&Slide) == Progress::Running {
        assert!(solver.iterations() < 200, "{}", solver.best());
    }
    assert!((solver.best()[0] - 100.0).abs() < 1e-3, "{}", solver.best());
}

/// Other work can go on between iterations, and the answer is the same.
#[test]
fn it_can_work_in_small_portions() {
    let mut at_once = Mpc::<f32, _, 4, 1, 20, 2>::new(task(3.0, 0.4), DT as f32);
    let mut portions = at_once;
    let state = Vector4::new(0.0, 0.0, 0.4, 0.0);
    let expected = at_once.step(&state, Elapsed::START).unwrap();
    assert!(portions.begin(&state, Elapsed::START));
    let mut calls = 0;
    let decision = loop {
        calls += 1;
        if let Some(decision) = portions.advance() {
            break decision;
        }
    };
    assert_eq!(decision, expected);
    assert_eq!(portions.state(), at_once.state());
    assert!(calls >= decision.iterations);
}

#[test]
fn it_goes_on_from_a_saved_state() {
    let mut first = Mpc::<f64, _, 4, 1, 20, 2>::new(task(3.0, 0.4), DT).with_iterations(30);
    let mut second = first;
    let state = Vector4::new(0.0, 0.0, 3.0, 0.0);
    first.step(&state, START).unwrap();
    second.restore(first.state());
    let time = Elapsed::seconds(DT);
    assert_eq!(first.step(&state, time), second.step(&state, time));
}

/// Only the plan's timing matters here, so do not let it improve anything.
#[test]
fn a_plan_moves_on_with_the_time() {
    let plan = SMatrix::<f64, 1, 4>::new(0.1, 0.2, 0.3, 0.4);
    let after = |times: &[f64]| {
        let mut mpc = Mpc::<f64, _, 1, 1, 4>::new(Push { target: 0.0 }, 0.1).with_iterations(0);
        mpc.suggest(plan);
        for time in times {
            assert!(mpc.begin(&Vector1::new(0.0), Elapsed::seconds(*time)));
        }
        *mpc.inputs()
    };
    let two = SMatrix::<f64, 1, 4>::new(0.3, 0.4, 0.4, 0.4);
    assert_eq!(after(&[0.0]), plan);
    assert_eq!(after(&[0.2]), two);
    // Uneven, but together they are two steps.
    assert_eq!(after(&[0.06, 0.03, 0.12]), two);
    // Called four times as often as planned.
    assert_eq!(after(&[0.025; 8]), two);
    // The whole plan is over.
    assert_eq!(after(&[0.5]), SMatrix::<f64, 1, 4>::zeros());
}

/// The inputs may have any shape, such as a thrust in any direction.
#[test]
fn it_steers_a_thrust_within_a_circle() {
    struct Boat;
    impl<S: Real> Task<S, 4, 2> for Boat {
        fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector2<T>) -> Vector4<T> {
            let dt = T::constant(0.2);
            Vector4::new(
                x[0] + x[2] * dt,
                x[1] + x[3] * dt,
                x[2] + u[0] * dt,
                x[3] + u[1] * dt,
            )
        }
        fn cost<T: Number<S>>(&self, _: usize, x: &Vector4<T>, u: &Vector2<T>) -> T {
            x[0].squared() + x[1].squared() + (u[0].squared() + u[1].squared()) * T::constant(0.01)
        }
        fn final_cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
            x.map(Number::<S>::squared).sum() * T::constant(10.0)
        }
        fn allowed(&self) -> impl Set<S, 2> {
            Ball {
                center: Vector2::zeros(),
                radius: S::one(),
            }
        }
    }
    let mut control = Mpc::<f32, Boat, 4, 2, 15>::new(Boat, 0.2);
    // Far off in the direction (3, 4), so it pushes the other way with all it has.
    let mut state = Vector4::new(3.0, 4.0, 0.0, 0.0);
    let first = control.step(&state, Elapsed::START).unwrap().input;
    assert!((first - Vector2::new(-0.6, -0.8)).norm() < 0.01, "{first}");
    for _ in 0..80 {
        let decision = control.step(&state, Elapsed::seconds(0.2)).unwrap();
        assert!(decision.input.norm() <= 1.0 + 1e-6);
        state = Boat.next(&state, &decision.input);
    }
    assert!(state.norm() < 0.02, "{state}");
}
