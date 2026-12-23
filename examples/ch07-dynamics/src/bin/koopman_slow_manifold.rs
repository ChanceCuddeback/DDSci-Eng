//! Section 7.4 (Fig. 7.11): a finite-dimensional Koopman embedding of the nonlinear
//! slow-manifold system `ẋ₁ = μ x₁`, `ẋ₂ = λ (x₂ − x₁²)` with `μ = −0.05`,
//! `λ = −1` (Eqs. 7.72–7.74, `CH07_SEC04_Koopman`).
//!
//! With `y = (x₁, x₂, x₁²)` the dynamics are linear, `ẏ = K y` (Eq. 7.73a). The left
//! panel follows the notebook: trajectories of the linear system from
//! `y₀ = (1.5, −1, 2.25)`, `(1, −1, 1)` and `(2, −1, 4)` (all on the constraint surface
//! `y₃ = y₁²`) and their shadows on the plane `y₃ = −1`, with wireframes of the
//! attracting manifold `y₂ = y₁²` (red), the constraint `y₃ = y₁²` (blue) and the
//! slow subspace of `K` (green). The notebook draws the surfaces shaded; here they are
//! wireframes.
//!
//! The book derives `K` by hand. The right panels find it from data instead: extended
//! DMD (`skeg_lab::sysid::edmd`) on samples of the nonlinear system, with the dictionary
//! `(x₁, x₂, x₁²)`, recovers the eigenvalues `μ, λ, 2μ` and the eigenfunction
//! `φ_λ = x₂ − b x₁²`, `b = λ / (λ − 2μ)`, and predicts new trajectories. Plain DMD on
//! `(x₁, x₂)` alone, a linear model of a nonlinear system, cannot.
//!
//! Run: `cargo run --release -p ch07-dynamics --bin koopman_slow_manifold`

use ch07_dynamics::{figure_path, row, simulate, times};
use skeg_lab::Mat;
use skeg_lab::core::linalg::expm;
use skeg_lab::dynamics::systems::SlowManifold;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Plot3d, Series, Series3d};
use skeg_lab::sysid::edmd;

const RED: RGBColor = RGBColor(230, 120, 120);
const BLUE: RGBColor = RGBColor(120, 140, 230);
const GREEN: RGBColor = RGBColor(77, 179, 77);
const BLACK: RGBColor = RGBColor(0, 0, 0);

fn grid(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| lo + (hi - lo) * k as f64 / (n - 1) as f64)
        .collect()
}

/// Lines of the surface `(u, v) ↦ f(u, v)` along both parameter directions.
fn wireframe(
    us: &[f64],
    vs: &[f64],
    f: impl Fn(f64, f64) -> [f64; 3],
    color: RGBColor,
) -> Vec<Series3d> {
    let fine_u = grid(us[0], us[us.len() - 1], 60);
    let fine_v = grid(vs[0], vs[vs.len() - 1], 60);
    let line = |pts: Vec<[f64; 3]>| {
        let c = |i: usize| pts.iter().map(|p| p[i]).collect::<Vec<_>>();
        Series3d::line(&c(0), &c(1), &c(2)).color(color)
    };
    let mut out: Vec<Series3d> = vs
        .iter()
        .map(|&v| line(fine_u.iter().map(|&u| f(u, v)).collect()))
        .collect();
    out.extend(
        us.iter()
            .map(|&u| line(fine_v.iter().map(|&v| f(u, v)).collect())),
    );
    out
}

/// Fit `Ψ_Y ≈ K Ψ_X` on the dictionary `psi`, from sample pairs of trajectories.
fn fit(trajs: &[Mat], psi: &dyn Fn(f64, f64) -> Vec<f64>) -> anyhow::Result<skeg_lab::sysid::Edmd> {
    let pairs: Vec<(Vec<f64>, Vec<f64>)> = trajs
        .iter()
        .flat_map(|t| {
            (0..t.ncols() - 1)
                .map(move |k| (psi(t[(0, k)], t[(1, k)]), psi(t[(0, k + 1)], t[(1, k + 1)])))
        })
        .collect();
    let p = pairs[0].0.len();
    let px = Mat::from_fn(p, pairs.len(), |i, k| pairs[k].0[i]);
    let py = Mat::from_fn(p, pairs.len(), |i, k| pairs[k].1[i]);
    Ok(edmd(px.as_ref(), py.as_ref())?)
}

fn main() -> anyhow::Result<()> {
    let sys = SlowManifold::default();
    let k_gen = sys.koopman_matrix();

    // Left: the linear Koopman system in y.
    let ts: Vec<f64> = (0..2000).map(|k| f64::from(k) * 0.5).collect();
    let mut koop = Plot3d::new()
        .title("Koopman embedding y = (x1, x2, x1^2)")
        .axis_labels("y1", "y2", "y3")
        .view(0.35, 0.18)
        .range(0, -2.0, 2.0)
        .range(1, -1.0, 4.0)
        .range(2, -1.0, 4.0);
    let b = sys.eigenfunction_coefficient();
    let (y1s, y23s) = (grid(-2.0, 2.0, 9), grid(-1.0, 4.0, 6));
    for s in wireframe(&y1s, &y23s, |u, v| [u, u * u, v], RED)
        .into_iter()
        .chain(wireframe(&y1s, &y23s, |u, v| [u, v, u * u], BLUE))
        .chain(wireframe(
            &y1s,
            &grid(0.0, 3.6, 5),
            |u, v| [u, v, v / b],
            GREEN,
        ))
    {
        koop = koop.series(s);
    }
    let xs = grid(-1.85, 1.85, 41);
    let sq: Vec<f64> = xs.iter().map(|v| v * v).collect();
    let bsq: Vec<f64> = sq.iter().map(|v| v * b).collect();
    koop = koop.series(Series3d::line(&xs, &bsq, &sq).color(GREEN).width(3));
    for y0 in [[1.5, -1.0, 2.25], [1.0, -1.0, 1.0], [2.0, -1.0, 4.0]] {
        let y: Vec<[f64; 3]> = ts
            .iter()
            .map(|&t| {
                let e = expm((&k_gen * t).as_ref());
                let v = &e * Mat::from_fn(3, 1, |i, _| y0[i]);
                [v[(0, 0)], v[(1, 0)], v[(2, 0)]]
            })
            .collect();
        let c = |i: usize| y.iter().map(|p| p[i]).collect::<Vec<_>>();
        koop = koop
            .series(Series3d::line(&c(0), &c(1), &c(2)).color(BLACK).width(2))
            .series(Series3d::line(&c(0), &c(1), &vec![-1.0; y.len()]).color(BLACK));
    }

    // Right: EDMD from data. Training trajectories from a ring of initial conditions.
    let dt = 0.1;
    let starts = [-2.0, -1.0, 1.0, 2.0]
        .into_iter()
        .flat_map(|a| [[a, -1.0], [a, 4.0]]);
    let trajs: Vec<Mat> = starts.map(|x0| simulate(&sys, &x0, dt, 50, 10)).collect();
    let koopman = fit(&trajs, &|a, b| vec![a, b, a * a])?;
    let linear = fit(&trajs, &|a, b| vec![a, b])?;
    let show = |name: &str, e: &skeg_lab::sysid::Edmd| {
        let mut w: Vec<f64> = e.continuous_eigenvalues(dt).iter().map(|c| c.re).collect();
        w.sort_by(f64::total_cmp);
        println!("{name}: continuous eigenvalues {w:.6?}");
    };
    println!(
        "true: μ = {}, λ = {}, 2μ = {}",
        sys.mu,
        sys.lambda,
        2.0 * sys.mu
    );
    show("EDMD on (x1, x2, x1^2)", &koopman);
    show("DMD on (x1, x2)       ", &linear);
    // Eigenfunction for the eigenvalue nearest e^{λ dt}.
    let target = (sys.lambda * dt).exp();
    let j = (0..3)
        .min_by(|&a, &c| {
            (koopman.eigenvalues[a].re - target)
                .abs()
                .total_cmp(&(koopman.eigenvalues[c].re - target).abs())
        })
        .unwrap_or(0);
    let xi: Vec<f64> = (0..3).map(|i| koopman.eigenfunctions[(i, j)].re).collect();
    println!(
        "φ_λ from data ∝ x2 {:+.6} x1^2 {:+.2e} x1 (exact: x2 - {b:.6} x1^2)",
        xi[2] / xi[1],
        xi[0] / xi[1]
    );

    // Prediction from a new initial condition, compared with the truth.
    let (x0, n) = ([1.8, 3.0], 401);
    let truth = simulate(&sys, &x0, dt, n, 10);
    let predict = |e: &skeg_lab::sysid::Edmd, psi0: Vec<f64>| {
        let mut y = Mat::from_fn(psi0.len(), 1, |i, _| psi0[i]);
        let mut out = vec![y[(1, 0)]];
        for _ in 1..n {
            y = &e.k * &y;
            out.push(y[(1, 0)]);
        }
        out
    };
    let pk = predict(&koopman, vec![x0[0], x0[1], x0[0] * x0[0]]);
    let pl = predict(&linear, vec![x0[0], x0[1]]);
    let t = times(n, dt);
    let err = |p: &[f64]| {
        p.iter()
            .zip(row(&truth, 1))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    println!(
        "max |x2 error| over t in [0, 40]: EDMD {:.2e}, DMD {:.2e}",
        err(&pk),
        err(&pl)
    );

    let mut plane = LinePlot::new()
        .title("Nonlinear system: training data")
        .x_label("x1")
        .y_label("x2")
        .series(
            Series::line(&xs, &sq)
                .color(RED)
                .width(2)
                .label("x2 = x1^2"),
        )
        .series(
            Series::line(&xs, &bsq)
                .color(GREEN)
                .width(2)
                .label("x2 = b x1^2"),
        );
    for tr in &trajs {
        plane = plane.series(Series::line(&row(tr, 0), &row(tr, 1)).color(BLACK));
    }
    let path = figure_path("koopman_slow_manifold.png");
    Figure::new(1, 3)
        .panel_size(620, 560)
        .panel(koop)
        .panel(plane)
        .panel(
            LinePlot::new()
                .title("Prediction of x2 from x(0) = (1.8, 3)")
                .x_label("t")
                .series(
                    Series::line(&t, &row(&truth, 1))
                        .color(BLACK)
                        .width(2)
                        .label("true"),
                )
                .series(
                    Series::line(&t, &pk)
                        .dashed()
                        .label("EDMD on (x1, x2, x1^2)"),
                )
                .series(Series::line(&t, &pl).dashed().label("DMD on (x1, x2)")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
