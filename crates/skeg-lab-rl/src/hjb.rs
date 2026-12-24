//! Optimal nonlinear control by solving the Hamilton–Jacobi–Bellman equation on a
//! grid.
//!
//! For `ẋ = f(x, u)` and running cost `L(x, u)` discounted at rate `ρ`, the
//! optimal cost-to-go `V(x) = min ∫₀^∞ e^{−ρt} L(x, u) dt` satisfies the HJB
//! equation
//!
//! ```text
//! ρ V(x) = min_u [ L(x, u) + ∇V(x) · f(x, u) ].
//! ```
//!
//! Holding `u` for a short step `Δt` turns this into the Bellman equation of RL,
//!
//! ```text
//! V(x) = min_u [ L(x, u) Δt + γ V(x⁺) ],   γ = e^{−ρΔt},   x⁺ = x after Δt,
//! ```
//!
//! (with the running cost over the step integrated by the trapezoid rule), which
//! [`solve_hjb`] solves by value iteration, reading `V(x⁺)` off the grid by
//! bilinear interpolation (a semi-Lagrangian scheme). As `Δt` and the grid
//! spacing shrink it converges to the HJB solution. For linear dynamics and
//! quadratic cost the exact answer is LQR: `V(x) = xᵀSx` with `S` from the Riccati
//! equation (for `A − (ρ/2)I` when `ρ > 0`).
//!
//! The grid has two state dimensions and one input; that is enough for the
//! pendulum and the double integrator, and the cost grows exponentially with
//! dimension (Bellman's curse of dimensionality), which is why RL approximates
//! `V` with function approximators instead of tables.

use skeg_lab_dynamics::{Dynamics, rk4_step};

/// One grid axis: `n` points on `[lo, hi]`, or `n` points on `[lo, hi)` wrapping
/// around if `periodic` (for angles).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    /// Lower end.
    pub lo: f64,
    /// Upper end (excluded if periodic).
    pub hi: f64,
    /// Number of points.
    pub n: usize,
    /// Whether the axis wraps around (`hi` ≡ `lo`).
    pub periodic: bool,
}

impl Axis {
    /// A bounded axis with `n` points including both ends.
    pub fn bounded(lo: f64, hi: f64, n: usize) -> Self {
        Self {
            lo,
            hi,
            n,
            periodic: false,
        }
    }

    /// A periodic axis with `n` points on `[lo, hi)`.
    pub fn periodic(lo: f64, hi: f64, n: usize) -> Self {
        Self {
            lo,
            hi,
            n,
            periodic: true,
        }
    }

    /// Spacing between points.
    pub fn step(&self) -> f64 {
        if self.periodic {
            (self.hi - self.lo) / self.n as f64
        } else {
            (self.hi - self.lo) / (self.n - 1) as f64
        }
    }

    /// Coordinate of point `i`.
    pub fn point(&self, i: usize) -> f64 {
        self.lo + i as f64 * self.step()
    }

    /// The two neighbouring points of `x` and the weight on the upper one.
    /// Bounded axes clamp `x` into range; periodic axes wrap it.
    fn locate(&self, x: f64) -> (usize, usize, f64) {
        let h = self.step();
        if self.periodic {
            let span = self.hi - self.lo;
            let u = (x - self.lo).rem_euclid(span) / h;
            let i = (u.floor() as usize).min(self.n - 1);
            (i, (i + 1) % self.n, u - i as f64)
        } else {
            let u = ((x - self.lo) / h).clamp(0.0, (self.n - 1) as f64);
            let i = (u.floor() as usize).min(self.n - 2);
            (i, i + 1, u - i as f64)
        }
    }
}

/// A 2-D tensor-product grid; node `(i, j)` has index `i · n₁ + j`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid2 {
    /// The two axes, in state order.
    pub axes: [Axis; 2],
}

impl Grid2 {
    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.axes[0].n * self.axes[1].n
    }

    /// Whether the grid has no nodes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Coordinates of node `k`.
    pub fn node(&self, k: usize) -> [f64; 2] {
        let n1 = self.axes[1].n;
        [self.axes[0].point(k / n1), self.axes[1].point(k % n1)]
    }

    /// The four nodes around `x` and their bilinear weights.
    fn stencil(&self, x: &[f64]) -> ([usize; 4], [f64; 4]) {
        let (i0, i1, a) = self.axes[0].locate(x[0]);
        let (j0, j1, b) = self.axes[1].locate(x[1]);
        let n1 = self.axes[1].n;
        (
            [i0 * n1 + j0, i0 * n1 + j1, i1 * n1 + j0, i1 * n1 + j1],
            [(1.0 - a) * (1.0 - b), (1.0 - a) * b, a * (1.0 - b), a * b],
        )
    }

    /// Bilinear interpolation of nodal `values` at `x`.
    pub fn interpolate(&self, values: &[f64], x: &[f64]) -> f64 {
        let (idx, w) = self.stencil(x);
        idx.iter().zip(w).map(|(&k, wk)| wk * values[k]).sum()
    }
}

/// One precomputed `(node, control)` transition.
#[derive(Clone, Copy, Debug)]
struct Transition {
    idx: [u32; 4],
    w: [f64; 4],
    cost: f64,
}

/// Settings for [`solve_hjb`].
#[derive(Clone, Debug, PartialEq)]
pub struct HjbConfig {
    /// The grid.
    pub grid: Grid2,
    /// Candidate inputs (a scalar input, discretized).
    pub controls: Vec<f64>,
    /// Time step `Δt` over which each input is held.
    pub dt: f64,
    /// Continuous discount rate `ρ ≥ 0` (`γ = e^{−ρΔt}`).
    pub discount_rate: f64,
    /// Stop when the largest change in a sweep is below this.
    pub tol: f64,
    /// Maximum number of sweeps.
    pub max_iter: usize,
}

/// The solved value function and what is needed to act on it.
#[derive(Clone, Debug)]
pub struct HjbSolution {
    /// The settings used.
    pub config: HjbConfig,
    /// `V` at each grid node.
    pub values: Vec<f64>,
    /// Index into `config.controls` of the optimal input at each node.
    pub policy: Vec<usize>,
    /// Largest value change per sweep.
    pub history: Vec<f64>,
}

impl HjbSolution {
    /// `V(x)` by interpolation.
    pub fn value(&self, x: &[f64]) -> f64 {
        self.config.grid.interpolate(&self.values, x)
    }

    /// The optimal input at node `k`.
    pub fn node_control(&self, k: usize) -> f64 {
        self.config.controls[self.policy[k]]
    }

    /// The best input at an arbitrary `x`, by one-step lookahead on the
    /// interpolated `V` (sharper than interpolating the nodal policy, which
    /// blurs bang-bang switching curves).
    pub fn control<D, C>(&self, system: &D, cost: C, x: &[f64]) -> f64
    where
        D: Dynamics + ?Sized,
        C: Fn(&[f64], f64) -> f64,
    {
        let cfg = &self.config;
        let gamma = (-cfg.discount_rate * cfg.dt).exp();
        cfg.controls
            .iter()
            .map(|&u| {
                let next = rk4_step(system, 0.0, x, &[u], cfg.dt);
                (
                    u,
                    0.5 * cfg.dt * (cost(x, u) + cost(&next, u)) + gamma * self.value(&next),
                )
            })
            .fold((0.0, f64::INFINITY), |best, cur| {
                if cur.1 < best.1 { cur } else { best }
            })
            .0
    }
}

/// Solve the discounted HJB equation for a two-state, one-input `system` with
/// running cost `cost(x, u)` by semi-Lagrangian value iteration (see the
/// module docs).
///
/// # Panics
///
/// If the system is not two-state/one-input, there are no controls, `dt ≤ 0`,
/// `discount_rate < 0`, or an axis has fewer than two points.
pub fn solve_hjb<D, C>(system: &D, cost: C, config: &HjbConfig) -> HjbSolution
where
    D: Dynamics + ?Sized,
    C: Fn(&[f64], f64) -> f64,
{
    assert!(
        system.state_dim() == 2 && system.input_dim() == 1,
        "solve_hjb needs a two-state, one-input system"
    );
    assert!(!config.controls.is_empty(), "need at least one control");
    assert!(
        config.dt > 0.0 && config.discount_rate >= 0.0,
        "need dt > 0, ρ ≥ 0"
    );
    assert!(
        config.grid.axes.iter().all(|a| a.n >= 2),
        "axes need ≥ 2 points"
    );

    let grid = &config.grid;
    let n = grid.len();
    let m = config.controls.len();
    assert!(u32::try_from(n).is_ok(), "grid too large");

    // Precompute every (node, control) transition once; sweeps are then gathers.
    let mut trans = Vec::with_capacity(n * m);
    for k in 0..n {
        let x = grid.node(k);
        for &u in &config.controls {
            let next = rk4_step(system, 0.0, &x, &[u], config.dt);
            let (idx, w) = grid.stencil(&next);
            trans.push(Transition {
                idx: idx.map(|i| i as u32),
                w,
                cost: 0.5 * config.dt * (cost(&x, u) + cost(&next, u)),
            });
        }
    }

    let gamma = (-config.discount_rate * config.dt).exp();
    let mut values = vec![0.0; n];
    let mut policy = vec![0; n];
    let mut history = Vec::new();
    for _ in 0..config.max_iter {
        let mut delta: f64 = 0.0;
        for k in 0..n {
            let (mut best, mut best_c) = (f64::INFINITY, 0);
            for (c, t) in trans[k * m..(k + 1) * m].iter().enumerate() {
                let v_next: f64 = t
                    .idx
                    .iter()
                    .zip(t.w)
                    .map(|(&i, w)| w * values[i as usize])
                    .sum();
                let q = t.cost + gamma * v_next;
                if q < best {
                    (best, best_c) = (q, c);
                }
            }
            delta = delta.max((best - values[k]).abs());
            values[k] = best;
            policy[k] = best_c;
        }
        history.push(delta);
        if delta < config.tol {
            break;
        }
    }
    HjbSolution {
        config: config.clone(),
        values,
        policy,
        history,
    }
}

#[cfg(test)]
mod tests {
    use skeg_lab_control::lqr;
    use skeg_lab_core::Mat;

    use super::*;

    /// `ẍ = u`.
    struct DoubleIntegrator;

    impl Dynamics for DoubleIntegrator {
        fn state_dim(&self) -> usize {
            2
        }
        fn input_dim(&self) -> usize {
            1
        }
        fn rhs(&self, _t: f64, x: &[f64], u: &[f64], dx: &mut [f64]) {
            dx[0] = x[1];
            dx[1] = u[0];
        }
    }

    #[test]
    fn interpolation_is_exact_for_bilinear_functions() {
        let grid = Grid2 {
            axes: [Axis::bounded(-1.0, 1.0, 5), Axis::bounded(0.0, 2.0, 9)],
        };
        let f = |x: [f64; 2]| 1.0 + 2.0 * x[0] - x[1] + 0.5 * x[0] * x[1];
        let values: Vec<f64> = (0..grid.len()).map(|k| f(grid.node(k))).collect();
        for x in [[0.1, 0.3], [-0.77, 1.9], [0.99, 0.01]] {
            assert!((grid.interpolate(&values, &x) - f(x)).abs() < 1e-12);
        }
    }

    #[test]
    fn periodic_axis_wraps() {
        let a = Axis::periodic(0.0, 1.0, 4); // points 0, .25, .5, .75
        let (i0, i1, w) = a.locate(0.875);
        assert_eq!((i0, i1), (3, 0));
        assert!((w - 0.5).abs() < 1e-12);
        let (i0, _, _) = a.locate(-0.1);
        assert_eq!(i0, 3);
    }

    #[test]
    fn double_integrator_converges_to_lqr() {
        let rho = 0.5;
        let cost = |x: &[f64], u: f64| x[0] * x[0] + x[1] * x[1] + u * u;
        let solve = |points: usize, dt: f64| {
            let config = HjbConfig {
                grid: Grid2 {
                    axes: [
                        Axis::bounded(-3.0, 3.0, points),
                        Axis::bounded(-3.0, 3.0, points),
                    ],
                },
                controls: (0..=80).map(|i| -8.0 + 0.2 * f64::from(i)).collect(),
                dt,
                discount_rate: rho,
                tol: 1e-8,
                max_iter: 5000,
            };
            solve_hjb(&DoubleIntegrator, cost, &config)
        };

        // Discounted LQR: Riccati for A − (ρ/2) I.
        let a = Mat::from_fn(2, 2, |i, j| [[-rho / 2.0, 1.0], [0.0, -rho / 2.0]][i][j]);
        let b = Mat::from_fn(2, 1, |i, _| [0.0, 1.0][i]);
        let s = lqr(
            a.as_ref(),
            b.as_ref(),
            Mat::identity(2, 2).as_ref(),
            Mat::identity(1, 1).as_ref(),
        )
        .expect("stabilizable")
        .s;
        let v_lqr = |x: [f64; 2]| {
            s[(0, 0)] * x[0] * x[0] + 2.0 * s[(0, 1)] * x[0] * x[1] + s[(1, 1)] * x[1] * x[1]
        };
        // Worst relative error away from the boundary, where clamping distorts V.
        let worst = |sol: &HjbSolution| {
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.5], [0.7, -0.7], [1.2, 1.2]]
                .into_iter()
                .map(|x| (sol.value(&x) - v_lqr(x)).abs() / v_lqr(x))
                .fold(0.0, f64::max)
        };

        // Measured: about 13 % and 7 % (coarser controls add error too: 10 % with a
        // 0.4 control step). Halving h and Δt roughly halves the error.
        let coarse = worst(&solve(61, 0.2));
        let fine = worst(&solve(121, 0.1));
        assert!(fine < 0.08, "fine-grid error {fine:.3}");
        assert!(
            fine < 0.7 * coarse,
            "no convergence: {coarse:.3} → {fine:.3}"
        );
    }
}
