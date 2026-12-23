//! Section 6.4 (Code 6.3, Fig. 6.11): stochastic (batch) gradient descent on the
//! two-well surface of Fig. 4.3(b),
//! `F = 1.5 − 1.6 e^{−0.05 (3 (x+3)² + (y+3)²)} + 0.5 − e^{−0.1 (3 (x−3)² + (y−3)²)}`,
//! sampled on a grid of spacing `h = 0.1` on `[−6, 6]²`. Each step draws 10 random
//! grid rows and 10 random grid columns and estimates `F` and its gradient by
//! bilinear interpolation on that 10 × 10 subgrid (100 of the 14 641 grid points),
//! then steps `x ← x − τ ∇F` with the book's `τ = 2`, for at most 50 steps or until
//! `|F_{k+1} − F_k| < 10⁻⁶`, from `(4, 0)`, `(0, −5)` and `(−5, 2)`.
//!
//! Where the book and notebook differ from the text:
//! * Code 6.3 draws new indices `ind1, ind2` each step but keeps interpolating on
//!   the first subgrid `i1, i2`, so its "stochastic" descent is gradient descent
//!   on one fixed coarse interpolant. Here a new subgrid is used at every step as
//!   the text describes; `--fixed-batch` reproduces the code as printed.
//! * The notebook redraws `i1, i2` but keeps the values `F[i1, i2]` of the first
//!   draw, so it interpolates old values at new coordinates; it also passes
//!   `x_grid[i1]` as x-coordinates for rows that are y-indices (transposing the
//!   surface), and uses `τ = 1.5` and 100 steps.
//! * MATLAB's `interp2` returns `NaN` outside the subgrid's bounding box, which
//!   would end a run; here points outside are clamped to the box.
//!
//! The gradient is sampled from the grid with central differences (MATLAB's
//! `gradient`), as in the book. Results depend on the random subgrids
//! (`--seed N`).
//!
//! A second figure compares the optimizers of `skeg_lab_nn` on a small network
//! (1–20–1, tanh) fitting `sin(3x) e^{−x²/4}`: full-batch gradient descent,
//! mini-batch SGD (batches of 10), SGD with momentum, and Adam.
//!
//! Run: `cargo run --release -p ch06-nn --bin sgd_surface [-- --fixed-batch] [--seed N]`

use ch06_nn::figure_path;
use skeg_lab::Mat;
use skeg_lab::core::grid::linspace;
use skeg_lab::nn::{Activation, Adam, Dense, FitOptions, Loss, Optimizer, Rng, Sequential, Sgd};
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Plot3d, Series, Series3d};

const N: usize = 121;
const H: f64 = 0.1;

fn surface(x: f64, y: f64) -> f64 {
    let f1 = 1.5 - 1.6 * (-0.05 * (3.0 * (x + 3.0).powi(2) + (y + 3.0).powi(2))).exp();
    f1 + (0.5 - (-0.1 * (3.0 * (x - 3.0).powi(2) + (y - 3.0).powi(2))).exp())
}

/// MATLAB's `gradient(F, h, h)`: `(∂F/∂x, ∂F/∂y)` with central differences inside
/// and one-sided differences on the edges. `F[(i, j)]` is at `(x_j, y_i)`.
fn grid_gradient(f: &Mat) -> (Mat, Mat) {
    let d = |a: f64, b: f64, span: usize| (b - a) / (span as f64 * H);
    let fx = Mat::from_fn(N, N, |i, j| {
        let (l, r) = (j.saturating_sub(1), (j + 1).min(N - 1));
        d(f[(i, l)], f[(i, r)], r - l)
    });
    let fy = Mat::from_fn(N, N, |i, j| {
        let (l, r) = (i.saturating_sub(1), (i + 1).min(N - 1));
        d(f[(l, j)], f[(r, j)], r - l)
    });
    (fx, fy)
}

/// Ten sorted random indices out of `0..N` (`sort(q(1:10))` with `q = randperm(n)`).
fn draw(rng: &mut Rng) -> Vec<usize> {
    let mut idx = rng.permutation(N)[..10].to_vec();
    idx.sort_unstable();
    idx
}

/// Bilinear interpolation of `v` on the subgrid with rows `rows` (y) and columns
/// `cols` (x), at `(px, py)` clamped into the subgrid's bounding box.
fn interp(v: &Mat, grid: &[f64], rows: &[usize], cols: &[usize], px: f64, py: f64) -> f64 {
    let locate = |idx: &[usize], p: f64| {
        let lo = grid[idx[0]];
        let hi = grid[idx[idx.len() - 1]];
        let p = p.clamp(lo, hi);
        let k = idx[..idx.len() - 1]
            .iter()
            .rposition(|&i| grid[i] <= p)
            .unwrap_or(0);
        let (a, b) = (grid[idx[k]], grid[idx[k + 1]]);
        (k, (p - a) / (b - a))
    };
    let (c, s) = locate(cols, px);
    let (r, t) = locate(rows, py);
    let at = |a: usize, b: usize| v[(rows[a], cols[b])];
    (1.0 - t) * ((1.0 - s) * at(r, c) + s * at(r, c + 1))
        + t * ((1.0 - s) * at(r + 1, c) + s * at(r + 1, c + 1))
}

/// Line segments of the level set `F = level` by marching squares.
fn contour(f: &Mat, grid: &[f64], level: f64) -> Vec<[(f64, f64); 2]> {
    let mut segs = Vec::new();
    for i in 0..N - 1 {
        for j in 0..N - 1 {
            // Corners counter-clockwise from (x_j, y_i).
            let p = [(j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1)];
            let mut cross = Vec::new();
            for e in 0..4 {
                let (a, b) = (p[e], p[(e + 1) % 4]);
                let (fa, fb) = (f[(a.1, a.0)], f[(b.1, b.0)]);
                if (fa < level) != (fb < level) {
                    let s = (level - fa) / (fb - fa);
                    let x = grid[a.0] + s * (grid[b.0] - grid[a.0]);
                    let y = grid[a.1] + s * (grid[b.1] - grid[a.1]);
                    cross.push((x, y));
                }
            }
            // Two crossings: one segment; four (a saddle): pair them in order.
            for pair in cross.chunks_exact(2) {
                segs.push([pair[0], pair[1]]);
            }
        }
    }
    segs
}

struct Path {
    x: Vec<f64>,
    y: Vec<f64>,
    f: Vec<f64>,
}

fn descend(
    start: (f64, f64),
    fixed: bool,
    data: (&Mat, &Mat, &Mat, &[f64]),
    rng: &mut Rng,
) -> Path {
    let (f, fx, fy, grid) = data;
    let tau = 2.0;
    let (mut i1, mut i2) = (draw(rng), draw(rng));
    let (mut x, mut y) = start;
    let mut path = Path {
        x: vec![x],
        y: vec![y],
        f: vec![interp(f, grid, &i1, &i2, x, y)],
    };
    let mut g = (
        interp(fx, grid, &i1, &i2, x, y),
        interp(fy, grid, &i1, &i2, x, y),
    );
    for _ in 0..50 {
        x -= tau * g.0;
        y -= tau * g.1;
        if !fixed {
            (i1, i2) = (draw(rng), draw(rng));
        }
        let fv = interp(f, grid, &i1, &i2, x, y);
        g = (
            interp(fx, grid, &i1, &i2, x, y),
            interp(fy, grid, &i1, &i2, x, y),
        );
        let done = (fv - path.f[path.f.len() - 1]).abs() < 1e-6;
        path.x.push(x);
        path.y.push(y);
        path.f.push(fv);
        if done {
            break;
        }
    }
    path
}

fn optimizer_comparison() -> anyhow::Result<()> {
    let x = Mat::from_fn(1, 200, |_, j| -3.0 + 6.0 * j as f64 / 199.0);
    let t = Mat::from_fn(1, 200, |_, j| {
        let v = x[(0, j)];
        (3.0 * v).sin() * (-v * v / 4.0).exp()
    });
    let runs: Vec<(&str, Option<usize>, Box<dyn Optimizer>)> = vec![
        (
            "gradient descent (full batch), 0.1",
            None,
            Box::new(Sgd::new(0.1)),
        ),
        ("SGD, batch 10, 0.1", Some(10), Box::new(Sgd::new(0.1))),
        (
            "SGD + momentum 0.9, batch 10, 0.01",
            Some(10),
            Box::new(Sgd::with_momentum(0.01, 0.9)),
        ),
        ("Adam, batch 10, 0.01", Some(10), Box::new(Adam::new(0.01))),
    ];
    let mut plot = LinePlot::new()
        .title("Training a 1-20-1 tanh network on sin(3x) exp(-x^2/4)")
        .x_label("epoch")
        .y_label("mean squared error")
        .log_y(true);
    for (k, (label, batch, mut opt)) in runs.into_iter().enumerate() {
        let mut rng = Rng::seed_from_u64(0);
        let mut net = Sequential::new()
            .with(Dense::new(1, 20, Activation::Tanh, &mut rng))
            .with(Dense::new(20, 1, Activation::Linear, &mut rng));
        let opts = FitOptions {
            loss: Loss::Mse,
            epochs: 500,
            batch_size: batch,
            ..FitOptions::default()
        };
        let h = net.fit(x.as_ref(), t.as_ref(), &opts, opt.as_mut(), &mut rng)?;
        let steps = 500 * batch.map_or(1, |b| 200 / b);
        println!(
            "{label}: loss {:.2e} after 500 epochs ({steps} steps)",
            h.train_loss[499]
        );
        let e: Vec<f64> = (1..=500).map(f64::from).collect();
        plot = plot.series(
            Series::line(&e, &h.train_loss)
                .label(label)
                .color(PALETTE[k])
                .width(2),
        );
    }
    let path = figure_path("sgd_optimizers.png");
    Figure::new(1, 1)
        .panel_size(800, 500)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let fixed = args.iter().any(|a| a == "--fixed-batch");
    let seed = args
        .iter()
        .position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1))
        .map_or(Ok(0), |s| s.parse())?;

    let grid = linspace(-6.0, 6.0, N);
    let f = Mat::from_fn(N, N, |i, j| surface(grid[j], grid[i]));
    let (fx, fy) = grid_gradient(&f);
    let mut rng = Rng::seed_from_u64(seed);

    let starts = [(4.0, 0.0), (0.0, -5.0), (-5.0, 2.0)];
    let colors = [
        RGBColor(220, 0, 0),
        RGBColor(0, 0, 220),
        RGBColor(200, 0, 200),
    ];
    let mut plan = LinePlot::new()
        .title(if fixed {
            "SGD, one fixed 10 x 10 subgrid (Code 6.3 as printed)"
        } else {
            "SGD, new 10 x 10 subgrid every step"
        })
        .x_label("x")
        .y_label("y")
        .x_range(-6.0, 6.0)
        .y_range(-6.0, 6.0);
    let gray = RGBColor(170, 170, 170);
    for level in linspace(0.2, 2.0, 10) {
        for s in contour(&f, &grid, level) {
            plan = plan.series(Series::line(&[s[0].0, s[1].0], &[s[0].1, s[1].1]).color(gray));
        }
    }
    let mut view = Plot3d::new()
        .title("f(x, y) with the SGD iterates")
        .axis_labels("x", "y", "f")
        .view(-2.3, 0.35);
    for k in (0..N).step_by(8) {
        let col: Vec<f64> = (0..N).map(|i| f[(i, k)]).collect();
        let row: Vec<f64> = (0..N).map(|j| f[(k, j)]).collect();
        let xk = vec![grid[k]; N];
        view = view
            .series(Series3d::line(&xk, &grid, &col).color(gray))
            .series(Series3d::line(&grid, &xk, &row).color(gray));
    }
    for (start, color) in starts.into_iter().zip(colors) {
        let p = descend(start, fixed, (&f, &fx, &fy, &grid), &mut rng);
        let last = p.x.len() - 1;
        println!(
            "from ({:+}, {:+}): {} steps, ends at ({:+.3}, {:+.3}), f = {:.4} (true {:.4})",
            start.0,
            start.1,
            last,
            p.x[last],
            p.y[last],
            p.f[last],
            surface(p.x[last], p.y[last])
        );
        let label = format!("start ({}, {})", start.0, start.1);
        plan = plan.series(Series::line(&p.x, &p.y).color(color)).series(
            Series::points(&p.x, &p.y)
                .label(label)
                .color(color)
                .width(4),
        );
        let lifted: Vec<f64> = p.f.iter().map(|v| v + 0.1).collect();
        view = view.series(Series3d::points(&p.x, &p.y, &lifted).color(color));
    }
    let name = if fixed {
        "sgd_surface_fixed.png"
    } else {
        "sgd_surface.png"
    };
    let path = figure_path(name);
    Figure::new(1, 2)
        .panel_size(620, 580)
        .panel(plan)
        .panel(view)
        .save(&path)?;
    println!("Wrote {}", path.display());

    optimizer_comparison()
}
