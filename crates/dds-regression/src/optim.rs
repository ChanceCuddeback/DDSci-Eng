//! Unconstrained optimization (Section 4.2).
//!
//! * [`nelder_mead`]: the derivative-free simplex method behind MATLAB's
//!   `fminsearch` and SciPy's `fmin`, step for step identical to SciPy's.
//! * [`brent`]: scalar minimization (SciPy's `brent`), used as an exact line search.
//! * [`gradient_descent`]: steepest descent with an exact line search, the method the
//!   book builds up in Eqs. 4.28–4.33.
//! * [`coordinate_search`]: alternating descent over one coordinate at a time on a grid.
//! * [`lbfgs`]: limited-memory BFGS with a strong-Wolfe line search, for smooth
//!   problems with an analytic gradient (the Huber regression in [`crate::robust`]).

/// Result of a minimization.
#[derive(Clone, Debug, PartialEq)]
pub struct Minimum {
    /// Minimizer found.
    pub x: Vec<f64>,
    /// Objective value at `x`.
    pub f: f64,
    /// Iterations performed ([`nelder_mead`] counts the initial simplex as one, like
    /// SciPy).
    pub iterations: usize,
    /// Objective evaluations.
    pub evaluations: usize,
    /// Whether the stopping tolerance was met (rather than an iteration limit).
    pub converged: bool,
}

/// Options for [`nelder_mead`], with SciPy `fmin`'s defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NelderMeadOptions {
    /// Stop when every vertex is within `xatol` of the best (entry-wise)…
    pub xatol: f64,
    /// …and every vertex value is within `fatol` of the best.
    pub fatol: f64,
    /// Iteration limit; `None` means `200 · n`.
    pub max_iter: Option<usize>,
    /// Evaluation limit; `None` means `200 · n`.
    pub max_evaluations: Option<usize>,
}

impl Default for NelderMeadOptions {
    fn default() -> Self {
        Self {
            xatol: 1e-4,
            fatol: 1e-4,
            max_iter: None,
            max_evaluations: None,
        }
    }
}

/// Minimize `f` by the Nelder–Mead simplex method, starting from `x0`.
///
/// This reproduces SciPy's `fmin` (non-adaptive variant) operation for operation: the
/// initial simplex perturbs each nonzero coordinate by 5% (zeros become `0.00025`),
/// and the reflection, expansion, contraction and shrink coefficients are 1, 2, ½, ½.
/// Given the same objective it visits the same points, so results agree to rounding.
///
/// # Panics
///
/// If `x0` is empty.
pub fn nelder_mead(
    mut f: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    opts: &NelderMeadOptions,
) -> Minimum {
    const NONZDELT: f64 = 0.05;
    const ZDELT: f64 = 0.000_25;
    let n = x0.len();
    assert!(n > 0, "x0 must not be empty");
    let max_iter = opts.max_iter.unwrap_or(200 * n);
    let max_evaluations = opts.max_evaluations.unwrap_or(200 * n);

    let evaluations = std::cell::Cell::new(0usize);
    let mut eval = |x: &[f64]| {
        evaluations.set(evaluations.get() + 1);
        f(x)
    };

    // Vertices and their values, kept sorted best first.
    let mut sim: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    sim.push(x0.to_vec());
    for k in 0..n {
        let mut y = x0.to_vec();
        y[k] = if y[k] == 0.0 {
            ZDELT
        } else {
            (1.0 + NONZDELT) * y[k]
        };
        sim.push(y);
    }
    let mut fsim: Vec<f64> = sim.iter().map(|x| eval(x)).collect();
    sort_simplex(&mut sim, &mut fsim);

    // x̄ + t (x̄ − x_worst), written as SciPy writes each move so rounding matches.
    let affine = |a: f64, xbar: &[f64], b: f64, worst: &[f64]| -> Vec<f64> {
        xbar.iter().zip(worst).map(|(m, w)| a * m - b * w).collect()
    };

    // SciPy counts the initial simplex as iteration 1 (and so stops after
    // `max_iter − 1` moves); keep its convention so counts can be compared.
    let mut iterations = 1;
    let mut converged = false;
    while evaluations.get() < max_evaluations && iterations < max_iter {
        let x_spread = sim[1..]
            .iter()
            .flat_map(|v| v.iter().zip(&sim[0]).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f64::max);
        let f_spread = fsim[1..]
            .iter()
            .map(|v| (fsim[0] - v).abs())
            .fold(0.0, f64::max);
        if x_spread <= opts.xatol && f_spread <= opts.fatol {
            converged = true;
            break;
        }

        let mut xbar = vec![0.0; n];
        for v in &sim[..n] {
            xbar.iter_mut().zip(v).for_each(|(m, x)| *m += x);
        }
        for m in &mut xbar {
            *m /= n as f64;
        }

        let worst = sim[n].clone();
        let xr = affine(2.0, &xbar, 1.0, &worst);
        let fxr = eval(&xr);
        let mut shrink = false;
        if fxr < fsim[0] {
            let xe = affine(3.0, &xbar, 2.0, &worst);
            let fxe = eval(&xe);
            (sim[n], fsim[n]) = if fxe < fxr { (xe, fxe) } else { (xr, fxr) };
        } else if fxr < fsim[n - 1] {
            (sim[n], fsim[n]) = (xr, fxr);
        } else if fxr < fsim[n] {
            // Outside contraction.
            let xc = affine(1.5, &xbar, 0.5, &worst);
            let fxc = eval(&xc);
            if fxc <= fxr {
                (sim[n], fsim[n]) = (xc, fxc);
            } else {
                shrink = true;
            }
        } else {
            // Inside contraction: (1 − ψ) x̄ + ψ x_worst.
            let xcc: Vec<f64> = xbar
                .iter()
                .zip(&worst)
                .map(|(m, w)| 0.5 * m + 0.5 * w)
                .collect();
            let fxcc = eval(&xcc);
            if fxcc < fsim[n] {
                (sim[n], fsim[n]) = (xcc, fxcc);
            } else {
                shrink = true;
            }
        }
        if shrink {
            let best = sim[0].clone();
            for j in 1..=n {
                sim[j] = best
                    .iter()
                    .zip(&sim[j])
                    .map(|(b, x)| b + 0.5 * (x - b))
                    .collect();
                fsim[j] = eval(&sim[j]);
            }
        }
        iterations += 1;
        sort_simplex(&mut sim, &mut fsim);
    }

    Minimum {
        x: sim.swap_remove(0),
        f: fsim[0],
        iterations,
        evaluations: evaluations.get(),
        converged,
    }
}

/// Stable sort of the vertices by value (NumPy's `argsort` is stable at these sizes).
fn sort_simplex(sim: &mut Vec<Vec<f64>>, fsim: &mut Vec<f64>) {
    let mut order: Vec<usize> = (0..fsim.len()).collect();
    order.sort_by(|&a, &b| fsim[a].total_cmp(&fsim[b]));
    let mut taken: Vec<Option<Vec<f64>>> = sim.drain(..).map(Some).collect();
    *sim = order
        .iter()
        .map(|&i| taken[i].take().expect("each index once"))
        .collect();
    *fsim = order.iter().map(|&i| fsim[i]).collect();
}

/// Minimize a scalar function by Brent's method (SciPy's `optimize.brent`).
///
/// `bracket = (a, b)` are two starting points; a downhill search first expands them
/// into a bracketing triple, so the minimum need not lie between them. `tol` is the
/// relative tolerance on the minimizer (SciPy's default is `1.48e-8`). Returns the
/// minimizer and its value.
pub fn brent(mut f: impl FnMut(f64) -> f64, bracket: (f64, f64), tol: f64) -> (f64, f64) {
    const CG: f64 = 0.381_966_0;
    const MINTOL: f64 = 1.0e-11;
    const MAX_ITER: usize = 500;

    let (xa, xb, xc, fb) = bracket_minimum(&mut f, bracket.0, bracket.1);
    let (mut x, mut w, mut v) = (xb, xb, xb);
    let (mut fx, mut fw, mut fv) = (fb, fb, fb);
    let (mut a, mut b) = if xa < xc { (xa, xc) } else { (xc, xa) };
    let mut deltax: f64 = 0.0;
    let mut rat: f64 = 0.0;
    for _ in 0..MAX_ITER {
        let tol1 = tol * x.abs() + MINTOL;
        let tol2 = 2.0 * tol1;
        let xmid = 0.5 * (a + b);
        if (x - xmid).abs() < tol2 - 0.5 * (b - a) {
            break;
        }
        let golden = |x: f64| {
            let d = if x >= xmid { a - x } else { b - x };
            (d, CG * d)
        };
        if deltax.abs() <= tol1 {
            (deltax, rat) = golden(x);
        } else {
            // Parabolic step through (v, w, x).
            let tmp1 = (x - w) * (fx - fv);
            let mut tmp2 = (x - v) * (fx - fw);
            let mut p = (x - v) * tmp2 - (x - w) * tmp1;
            tmp2 = 2.0 * (tmp2 - tmp1);
            if tmp2 > 0.0 {
                p = -p;
            }
            tmp2 = tmp2.abs();
            let dx_temp = deltax;
            deltax = rat;
            if p > tmp2 * (a - x) && p < tmp2 * (b - x) && p.abs() < (0.5 * tmp2 * dx_temp).abs() {
                rat = p / tmp2;
                let u = x + rat;
                if (u - a) < tol2 || (b - u) < tol2 {
                    rat = if xmid - x >= 0.0 { tol1 } else { -tol1 };
                }
            } else {
                (deltax, rat) = golden(x);
            }
        }
        let u = if rat.abs() < tol1 {
            if rat >= 0.0 { x + tol1 } else { x - tol1 }
        } else {
            x + rat
        };
        let fu = f(u);
        // Exact ties are meaningful: they mark points that coincide.
        #[expect(
            clippy::float_cmp,
            reason = "Brent's bookkeeping tests whether two points are the same point"
        )]
        if fu > fx {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                (v, w, fv, fw) = (w, u, fw, fu);
            } else if fu <= fv || v == x || v == w {
                (v, fv) = (u, fu);
            }
        } else {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            (v, w, x) = (w, x, u);
            (fv, fw, fx) = (fw, fx, fu);
        }
    }
    (x, fx)
}

/// Expand `(xa, xb)` downhill into `xa, xb, xc` with `f(xb) < f(xa), f(xc)`
/// (SciPy's `optimize.bracket`). Returns `(xa, xb, xc, f(xb))`.
fn bracket_minimum(f: &mut impl FnMut(f64) -> f64, xa: f64, xb: f64) -> (f64, f64, f64, f64) {
    const GOLD: f64 = 1.618_034;
    const VERY_SMALL: f64 = 1e-21;
    const GROW_LIMIT: f64 = 110.0;
    const MAX_ITER: usize = 1000;

    let (mut xa, mut xb) = (xa, xb);
    let (mut fa, mut fb) = (f(xa), f(xb));
    if fa < fb {
        (xa, xb, fa, fb) = (xb, xa, fb, fa);
    }
    let mut xc = xb + GOLD * (xb - xa);
    let mut fc = f(xc);
    let mut iter = 0;
    while fc < fb && iter < MAX_ITER {
        iter += 1;
        let tmp1 = (xb - xa) * (fb - fc);
        let tmp2 = (xb - xc) * (fb - fa);
        let val = tmp2 - tmp1;
        let denom = if val.abs() < VERY_SMALL {
            2.0 * VERY_SMALL
        } else {
            2.0 * val
        };
        let mut w = xb - ((xb - xc) * tmp2 - (xb - xa) * tmp1) / denom;
        let wlim = xb + GROW_LIMIT * (xc - xb);
        let mut fw;
        if (w - xc) * (xb - w) > 0.0 {
            fw = f(w);
            if fw < fc {
                return (xb, w, xc, fw);
            } else if fw > fb {
                return (xa, xb, w, fb);
            }
            w = xc + GOLD * (xc - xb);
            fw = f(w);
        } else if (w - wlim) * (wlim - xc) >= 0.0 {
            w = wlim;
            fw = f(w);
        } else if (w - wlim) * (xc - w) > 0.0 {
            fw = f(w);
            if fw < fc {
                (xb, xc) = (xc, w);
                w = xc + GOLD * (xc - xb);
                (fb, fc) = (fc, fw);
                fw = f(w);
            }
        } else {
            w = xc + GOLD * (xc - xb);
            fw = f(w);
        }
        (xa, xb, xc) = (xb, xc, w);
        (fa, fb, fc) = (fb, fc, fw);
    }
    (xa, xb, xc, fb)
}

/// The iterates of a descent method.
#[derive(Clone, Debug, PartialEq)]
pub struct DescentPath {
    /// Points visited, starting with the initial guess.
    pub points: Vec<Vec<f64>>,
    /// Objective value at each point.
    pub values: Vec<f64>,
    /// Whether the change in objective fell below the tolerance.
    pub converged: bool,
}

/// Steepest descent `x_{k+1} = x_k − δ ∇f(x_k)` with `δ` chosen by an exact line
/// search ([`brent`] on `F(δ) = f(x_k − δ ∇f(x_k))`, Eq. 4.32), as in Section 4.2.
///
/// Stops when `|f(x_{k+1}) − f(x_k)| < ftol` (the book uses `1e-6`) or after
/// `max_iter` steps.
pub fn gradient_descent(
    mut f: impl FnMut(&[f64]) -> f64,
    mut grad: impl FnMut(&[f64]) -> Vec<f64>,
    x0: &[f64],
    max_iter: usize,
    ftol: f64,
) -> DescentPath {
    let mut x = x0.to_vec();
    let mut fx = f(&x);
    let mut path = DescentPath {
        points: vec![x.clone()],
        values: vec![fx],
        converged: false,
    };
    let step = |x: &[f64], g: &[f64], d: f64| -> Vec<f64> {
        x.iter().zip(g).map(|(xi, gi)| xi - d * gi).collect()
    };
    for _ in 0..max_iter {
        let g = grad(&x);
        let (delta, _) = brent(|d| f(&step(&x, &g, d)), (0.0, 0.2), 1.48e-8);
        x = step(&x, &g, delta);
        let f_new = f(&x);
        path.points.push(x.clone());
        path.values.push(f_new);
        let done = (f_new - fx).abs() < ftol;
        fx = f_new;
        if done {
            path.converged = true;
            break;
        }
    }
    path
}

/// Alternating (coordinate) descent: starting from `x0`, repeatedly move along one
/// coordinate at a time to the grid point of `grids[k]` that minimizes `f`, cycling
/// through the coordinates for `sweeps` full passes. The book's Section 4.2 example
/// uses two sweeps in 2-D on a grid of spacing 0.1.
///
/// The path records the point after every one-coordinate move.
///
/// # Panics
///
/// If `grids.len() != x0.len()` or a grid is empty.
pub fn coordinate_search(
    mut f: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    grids: &[&[f64]],
    sweeps: usize,
) -> DescentPath {
    assert_eq!(grids.len(), x0.len(), "one grid per coordinate");
    assert!(
        grids.iter().all(|g| !g.is_empty()),
        "grids must be non-empty"
    );
    let mut x = x0.to_vec();
    let mut path = DescentPath {
        points: vec![x.clone()],
        values: vec![f(&x)],
        converged: true,
    };
    // The book searches y first, then x.
    for _ in 0..sweeps {
        for k in (0..x.len()).rev() {
            let mut best = (f64::INFINITY, x[k]);
            for &c in grids[k] {
                x[k] = c;
                let v = f(&x);
                if v < best.0 {
                    best = (v, c);
                }
            }
            x[k] = best.1;
            path.points.push(x.clone());
            path.values.push(best.0);
        }
    }
    path
}

/// Options for [`lbfgs`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LbfgsOptions {
    /// Number of correction pairs kept.
    pub memory: usize,
    /// Iteration limit.
    pub max_iter: usize,
    /// Stop when `‖∇f‖∞ ≤ gtol`.
    pub gtol: f64,
    /// Or when an iteration lowers `f` by less than `ftol · max(|f|, 1)`.
    pub ftol: f64,
}

impl Default for LbfgsOptions {
    fn default() -> Self {
        Self {
            memory: 10,
            max_iter: 10_000,
            gtol: 1e-10,
            ftol: 1e-15,
        }
    }
}

/// Minimize a smooth function by L-BFGS. `fg(x, g)` returns `f(x)` and writes
/// `∇f(x)` into `g`.
///
/// Each step uses the two-loop recursion for the search direction and a line search
/// satisfying the strong Wolfe conditions (`c₁ = 10⁻⁴`, `c₂ = 0.9`; Nocedal & Wright,
/// Algorithms 3.5–3.6 and 7.4). If the line search fails, the memory is cleared and a
/// steepest-descent step is tried before giving up.
pub fn lbfgs(
    mut fg: impl FnMut(&[f64], &mut [f64]) -> f64,
    x0: &[f64],
    opts: &LbfgsOptions,
) -> Minimum {
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut g = vec![0.0; n];
    let mut evaluations = 1;
    let mut fx = fg(&x, &mut g);
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(opts.memory);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(opts.memory);
    let mut converged = norm_inf(&g) <= opts.gtol;
    let mut iterations = 0;

    while !converged && iterations < opts.max_iter {
        iterations += 1;
        let mut d = two_loop(&g, &s_hist, &y_hist);
        let alpha0 = if s_hist.is_empty() {
            1.0 / norm_inf(&g).max(1.0)
        } else {
            1.0
        };
        let mut step = wolfe_search(&mut fg, &x, fx, &g, &d, alpha0, &mut evaluations);
        if step.is_none() && !s_hist.is_empty() {
            s_hist.clear();
            y_hist.clear();
            d = g.iter().map(|v| -v).collect();
            step = wolfe_search(
                &mut fg,
                &x,
                fx,
                &g,
                &d,
                1.0 / norm_inf(&g).max(1.0),
                &mut evaluations,
            );
        }
        let Some((x_new, f_new, g_new)) = step else {
            break;
        };
        let s: Vec<f64> = x_new.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        if dot(&s, &y) > f64::EPSILON * dot(&y, &y) {
            if s_hist.len() == opts.memory {
                s_hist.remove(0);
                y_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
        }
        let decrease = fx - f_new;
        (x, g) = (x_new, g_new);
        fx = f_new;
        converged = norm_inf(&g) <= opts.gtol || decrease <= opts.ftol * fx.abs().max(1.0);
    }
    Minimum {
        x,
        f: fx,
        iterations,
        evaluations,
        converged,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm_inf(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// L-BFGS direction `−H ∇f` by the two-loop recursion.
fn two_loop(g: &[f64], s_hist: &[Vec<f64>], y_hist: &[Vec<f64>]) -> Vec<f64> {
    let mut q: Vec<f64> = g.to_vec();
    let rho: Vec<f64> = s_hist
        .iter()
        .zip(y_hist)
        .map(|(s, y)| 1.0 / dot(s, y))
        .collect();
    let mut alpha = vec![0.0; s_hist.len()];
    for i in (0..s_hist.len()).rev() {
        alpha[i] = rho[i] * dot(&s_hist[i], &q);
        q.iter_mut()
            .zip(&y_hist[i])
            .for_each(|(qj, yj)| *qj -= alpha[i] * yj);
    }
    if let (Some(s), Some(y)) = (s_hist.last(), y_hist.last()) {
        let gamma = dot(s, y) / dot(y, y);
        for v in &mut q {
            *v *= gamma;
        }
    }
    for i in 0..s_hist.len() {
        let beta = rho[i] * dot(&y_hist[i], &q);
        q.iter_mut()
            .zip(&s_hist[i])
            .for_each(|(qj, sj)| *qj += (alpha[i] - beta) * sj);
    }
    for v in &mut q {
        *v = -*v;
    }
    q
}

/// One point of a line search: step length, value, slope along `d`, and the point and
/// gradient (kept so the accepted step needs no re-evaluation).
struct Trial {
    alpha: f64,
    f: f64,
    slope: f64,
    x: Vec<f64>,
    g: Vec<f64>,
}

/// Strong-Wolfe line search along `d` from `x` (Nocedal & Wright, Algorithm 3.5).
/// Returns the accepted point, value and gradient, or `None` if `d` is not a descent
/// direction or no acceptable step was found.
fn wolfe_search(
    fg: &mut impl FnMut(&[f64], &mut [f64]) -> f64,
    x: &[f64],
    f0: f64,
    g0: &[f64],
    d: &[f64],
    alpha0: f64,
    evaluations: &mut usize,
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    const C1: f64 = 1e-4;
    const C2: f64 = 0.9;
    let slope0 = dot(g0, d);
    if slope0 >= 0.0 || !slope0.is_finite() {
        return None;
    }
    let mut probe = |alpha: f64| -> Trial {
        *evaluations += 1;
        let xa: Vec<f64> = x.iter().zip(d).map(|(xi, di)| xi + alpha * di).collect();
        let mut ga = vec![0.0; x.len()];
        let fa = fg(&xa, &mut ga);
        Trial {
            alpha,
            f: fa,
            slope: dot(&ga, d),
            x: xa,
            g: ga,
        }
    };
    let armijo = |t: &Trial| t.f <= f0 + C1 * t.alpha * slope0 && t.f.is_finite();
    let curvature = |t: &Trial| t.slope.abs() <= -C2 * slope0;

    let mut prev = Trial {
        alpha: 0.0,
        f: f0,
        slope: slope0,
        x: x.to_vec(),
        g: g0.to_vec(),
    };
    let mut alpha = alpha0;
    for i in 0..40 {
        let t = probe(alpha);
        if !armijo(&t) || (i > 0 && t.f >= prev.f) {
            return zoom(&mut probe, prev, t, &armijo, &curvature);
        }
        if curvature(&t) {
            return Some((t.x, t.f, t.g));
        }
        if t.slope >= 0.0 {
            return zoom(&mut probe, t, prev, &armijo, &curvature);
        }
        prev = t;
        alpha *= 2.0;
    }
    None
}

/// Shrink the interval `[lo, hi]` (which contains a strong-Wolfe point) by safeguarded
/// cubic interpolation (Nocedal & Wright, Algorithm 3.6).
fn zoom(
    probe: &mut impl FnMut(f64) -> Trial,
    mut lo: Trial,
    mut hi: Trial,
    armijo: &impl Fn(&Trial) -> bool,
    curvature: &impl Fn(&Trial) -> bool,
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    for _ in 0..60 {
        let width = hi.alpha - lo.alpha;
        if width.abs() <= f64::EPSILON * lo.alpha.abs().max(1.0) {
            break;
        }
        // Minimizer of the cubic through (lo, f, slope) and (hi, f, slope), Eq. 3.59.
        let d1 = lo.slope + hi.slope - 3.0 * (lo.f - hi.f) / (lo.alpha - hi.alpha);
        let disc = d1 * d1 - lo.slope * hi.slope;
        let mut alpha = if disc >= 0.0 && hi.f.is_finite() {
            let d2 = width.signum() * disc.sqrt();
            hi.alpha - width * (hi.slope + d2 - d1) / (hi.slope - lo.slope + 2.0 * d2)
        } else {
            f64::NAN
        };
        let (a, b) = (lo.alpha + 0.1 * width, hi.alpha - 0.1 * width);
        let (min_ab, max_ab) = if a < b { (a, b) } else { (b, a) };
        if !alpha.is_finite() || alpha < min_ab || alpha > max_ab {
            alpha = lo.alpha + 0.5 * width;
        }
        let t = probe(alpha);
        if !armijo(&t) || t.f >= lo.f {
            hi = t;
        } else {
            if curvature(&t) {
                return Some((t.x, t.f, t.g));
            }
            if t.slope * (hi.alpha - lo.alpha) >= 0.0 {
                hi = lo;
            }
            lo = t;
        }
    }
    // Accept a sufficient decrease even without the curvature condition.
    (lo.alpha > 0.0).then_some((lo.x, lo.f, lo.g))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn rosenbrock(x: &[f64]) -> f64 {
        (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
    }

    #[test]
    fn nelder_mead_finds_rosenbrock_minimum() {
        let opts = NelderMeadOptions {
            xatol: 1e-10,
            fatol: 1e-12,
            max_iter: Some(5000),
            max_evaluations: Some(10_000),
        };
        let m = nelder_mead(rosenbrock, &[-1.2, 1.0], &opts);
        assert!(m.converged);
        assert_abs_diff_eq!(m.x[0], 1.0, epsilon = 1e-8);
        assert_abs_diff_eq!(m.x[1], 1.0, epsilon = 1e-8);
    }

    #[test]
    fn nelder_mead_respects_iteration_limit() {
        let m = nelder_mead(rosenbrock, &[-1.2, 1.0], &NelderMeadOptions::default());
        assert!(m.iterations <= 400 && m.evaluations <= 400 + 3);
    }

    #[test]
    fn brent_minimizes_quartic_outside_initial_bracket() {
        let (x, fx) = brent(
            |x| (x - 3.0).powi(2) + 0.1 * (x - 3.0).powi(4) + 2.0,
            (0.0, 0.2),
            1.48e-8,
        );
        assert_abs_diff_eq!(x, 3.0, epsilon = 1e-7);
        assert_abs_diff_eq!(fx, 2.0, epsilon = 1e-12);
        // Two local minima (0.5 and 3): from this bracket SciPy's brent stops at 0.5.
        let (x, _) = brent(
            |x| (x - 3.0).powi(2) * (1.0 + x * x) + 2.0,
            (0.0, 0.2),
            1.48e-8,
        );
        assert_abs_diff_eq!(x, 0.500_000_024_732_294_2, epsilon = 1e-15);
    }

    #[test]
    fn exact_line_search_matches_book_closed_form() {
        // f = x² + 3y²: the book's closed-form step δ (Eq. 4.35) gives these iterates.
        let path = gradient_descent(
            |p| p[0] * p[0] + 3.0 * p[1] * p[1],
            |p| vec![2.0 * p[0], 6.0 * p[1]],
            &[3.0, 2.0],
            100,
            1e-6,
        );
        let (mut x, mut y) = (3.0f64, 2.0f64);
        for p in &path.points[1..] {
            let del = (x * x + 9.0 * y * y) / (2.0 * x * x + 54.0 * y * y);
            (x, y) = ((1.0 - 2.0 * del) * x, (1.0 - 6.0 * del) * y);
            assert_abs_diff_eq!(p[0], x, epsilon = 1e-7);
            assert_abs_diff_eq!(p[1], y, epsilon = 1e-7);
        }
        assert!(path.converged);
    }

    #[test]
    fn coordinate_search_on_separable_quadratic_finishes_in_one_sweep() {
        let grid: Vec<f64> = (-60..=60).map(|i| f64::from(i) * 0.1).collect();
        let path = coordinate_search(
            |p| (p[0] - 1.0).powi(2) + 2.0 * (p[1] + 2.0).powi(2),
            &[4.0, 0.0],
            &[&grid, &grid],
            1,
        );
        let last = path.points.last().unwrap();
        assert_abs_diff_eq!(last[0], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(last[1], -2.0, epsilon = 1e-12);
        // y moves first.
        assert_abs_diff_eq!(path.points[1][0], 4.0);
    }

    #[test]
    fn lbfgs_minimizes_rosenbrock() {
        let m = lbfgs(
            |x, g| {
                g[0] = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]);
                g[1] = 200.0 * (x[1] - x[0] * x[0]);
                rosenbrock(x)
            },
            &[-1.2, 1.0],
            &LbfgsOptions::default(),
        );
        assert!(m.converged, "{m:?}");
        assert_abs_diff_eq!(m.x[0], 1.0, epsilon = 1e-8);
        assert_abs_diff_eq!(m.x[1], 1.0, epsilon = 1e-8);
    }

    #[test]
    fn lbfgs_solves_ill_conditioned_quadratic() {
        let scales = [1.0, 10.0, 100.0, 1e4];
        let m = lbfgs(
            |x, g| {
                let mut f = 0.0;
                for (i, s) in scales.iter().enumerate() {
                    let r = x[i] - i as f64;
                    f += 0.5 * s * r * r;
                    g[i] = s * r;
                }
                f
            },
            &[5.0; 4],
            &LbfgsOptions::default(),
        );
        for (i, xi) in m.x.iter().enumerate() {
            assert_abs_diff_eq!(*xi, i as f64, epsilon = 1e-9);
        }
    }
}
