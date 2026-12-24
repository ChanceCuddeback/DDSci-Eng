//! Basis pursuit by interior-point methods (Sections 3.2–3.4, 3.6):
//!
//! * `ε = 0`: `min ‖s‖₁` subject to `Θ s = y` (Eq. 3.10), a linear program, by a
//!   primal–dual interior-point method;
//! * `ε > 0`: `min ‖s‖₁` subject to `‖Θ s − y‖₂ ≤ ε` (Eq. 3.11, basis pursuit
//!   denoising), by the LASSO homotopy, which follows the piecewise-linear LASSO path
//!   exactly to the point where the residual norm reaches `ε`.
//!
//! The interior-point method follows Candès and Romberg's *ℓ1-magic* (`l1eq_pd`); its
//! Newton systems reduce to `p × p` solves, so the cost grows with the number of
//! measurements `p`, not the dimension `n`. The book solves these programs with CVX,
//! which also uses an interior-point method.
//!
//! Interior-point iterates approach the optimum but never reach its exact zeros, so
//! the `ε = 0` solver finishes by *polishing*: on the support the iterate reveals, the
//! linear system is solved exactly and a dual certificate is checked. The homotopy is
//! exact by construction and is checked the same way. When the certificate holds, the
//! solution is optimal to rounding.

use skeg_lab_core::linalg::{pinv, solve, solve_lstsq};
use skeg_lab_core::{Error, Mat, MatRef, Result};
use skeg_lab_decomp::Svd;

use crate::L1Solution;
use crate::l1::{mul, mul_t, norm};

/// Options for [`basis_pursuit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BpOptions {
    /// Stop when the duality gap falls below `tol · max(1, ‖s‖₁)`.
    pub tol: f64,
    /// Limit on interior-point iterations, or on homotopy steps for `ε > 0` (a few per
    /// support element).
    pub max_iter: usize,
    /// For `ε = 0`, finish with an exactly solved, certified support (module docs).
    pub polish: bool,
}

impl Default for BpOptions {
    fn default() -> Self {
        Self {
            tol: 1e-12,
            max_iter: 2000,
            polish: true,
        }
    }
}

/// Barrier parameter growth per outer iteration.
const MU: f64 = 10.0;
/// Armijo constant and backtracking factor for the line searches.
const ALPHA: f64 = 0.01;
const BETA: f64 = 0.5;

/// Basis pursuit: `min ‖s‖₁` subject to `‖Θ s − y‖₂ ≤ ε`; with `ε = 0` the
/// constraint is `Θ s = y`.
///
/// `Θ` is `p × n`, usually wide (`p < n`). For `ε = 0` it may be rank deficient
/// (repeated measurements, say) as long as `y` is consistent.
///
/// # Errors
///
/// * [`Error::Dimension`] if `y.len()` differs from the rows of `Θ`;
/// * [`Error::InvalidArgument`] if `ε < 0`, if `ε = 0` and `y` is outside the range
///   of `Θ` (infeasible), or if `ε > 0` and the homotopy runs out of steps before the
///   residual norm reaches `ε` (the least-squares residual is at least `ε`, so the
///   problem is infeasible, or `max_iter` is too small);
/// * SVD failures.
pub fn basis_pursuit(
    theta: MatRef<'_>,
    y: &[f64],
    eps: f64,
    opts: &BpOptions,
) -> Result<L1Solution> {
    let p = theta.nrows();
    if y.len() != p {
        return Err(Error::Dimension(format!(
            "Θ has {p} rows, y has {}",
            y.len()
        )));
    }
    if eps < 0.0 || !eps.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "ε must be finite and ≥ 0, got {eps}"
        )));
    }
    if norm(y) <= eps {
        // s = 0 is feasible, and nothing has a smaller L1 norm.
        return Ok(L1Solution {
            x: vec![0.0; theta.ncols()],
            iterations: 0,
            converged: true,
            certified: true,
        });
    }
    if eps == 0.0 {
        return equality(theta, y, opts);
    }
    // Follow the homotopy with ‖y‖ = 1 (s, y and ε scale together), so its relative
    // tolerances suit any data scale.
    let scale = norm(y);
    let ys: Vec<f64> = y.iter().map(|v| v / scale).collect();
    let mut sol = denoise(theta, &ys, eps / scale, opts)?;
    for v in &mut sol.x {
        *v *= scale;
    }
    Ok(sol)
}

/// Constraints with orthonormal rows and the same feasible set `{s : Θ s = y}`:
/// `A = Vᵣᵀ`, `b = Σᵣ⁻¹ Uᵣᵀ y` from the thin SVD. Also returns `Uᵣ Σᵣ⁻¹`, which maps
/// a dual vector `v` for `A` to one for `Θ` (`Θᵀ Uᵣ Σᵣ⁻¹ v = Aᵀ v`).
fn orthonormal_constraints(theta: MatRef<'_>, y: &[f64]) -> Result<(Mat, Vec<f64>, Mat)> {
    let svd = Svd::new(theta)?;
    let cutoff = theta.nrows().max(theta.ncols()) as f64
        * f64::EPSILON
        * svd.s.first().copied().unwrap_or(0.0);
    let r = svd.s.iter().take_while(|&&s| s > cutoff).count();
    let uty: Vec<f64> = (0..r)
        .map(|k| svd.u.col(k).iter().zip(y).map(|(a, b)| a * b).sum())
        .collect();
    // y must lie in the range of Θ: compare it with its projection U Uᵀ y.
    let outside = (0..y.len())
        .map(|i| y[i] - (0..r).map(|k| svd.u[(i, k)] * uty[k]).sum::<f64>())
        .map(|d| d * d)
        .sum::<f64>()
        .sqrt();
    if outside > 1e-9 * norm(y) {
        return Err(Error::InvalidArgument(format!(
            "Θ s = y is infeasible: y is {outside:e} from the range of Θ"
        )));
    }
    let a = Mat::from_fn(r, theta.ncols(), |k, j| svd.v[(j, k)]);
    let b = (0..r).map(|k| uty[k] / svd.s[k]).collect();
    let dual_map = Mat::from_fn(theta.nrows(), r, |i, k| svd.u[(i, k)] / svd.s[k]);
    Ok((a, b, dual_map))
}

/// Primal–dual interior point for `min Σu` s.t. `A x = b`, `−u ≤ x ≤ u` (`l1eq_pd`),
/// on orthonormalized constraints, then polish.
#[expect(
    clippy::too_many_lines,
    reason = "one interior-point loop, kept together to follow l1eq_pd"
)]
fn equality(theta: MatRef<'_>, y: &[f64], opts: &BpOptions) -> Result<L1Solution> {
    let (a, b, dual_map) = orthonormal_constraints(theta, y)?;
    let n = a.ncols();
    // Minimum-norm feasible start (A Aᵀ = I), and u strictly above |x|.
    let mut x = mul_t(a.as_ref(), &b);
    let xmax = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut u: Vec<f64> = x.iter().map(|v| 0.95 * v.abs() + 0.10 * xmax).collect();
    let mut fu1: Vec<f64> = x.iter().zip(&u).map(|(x, u)| x - u).collect();
    let mut fu2: Vec<f64> = x.iter().zip(&u).map(|(x, u)| -x - u).collect();
    let mut l1: Vec<f64> = fu1.iter().map(|f| -1.0 / f).collect();
    let mut l2: Vec<f64> = fu2.iter().map(|f| -1.0 / f).collect();
    let diff: Vec<f64> = l1.iter().zip(&l2).map(|(a, b)| a - b).collect();
    let mut v: Vec<f64> = mul(a.as_ref(), &diff).iter().map(|t| -t).collect();
    let mut atv = mul_t(a.as_ref(), &v);
    let mut rpri: Vec<f64> = mul(a.as_ref(), &x)
        .iter()
        .zip(&b)
        .map(|(p, q)| p - q)
        .collect();

    let gap = |fu1: &[f64], fu2: &[f64], l1: &[f64], l2: &[f64]| -> f64 {
        -(fu1.iter().zip(l1).map(|(f, l)| f * l).sum::<f64>()
            + fu2.iter().zip(l2).map(|(f, l)| f * l).sum::<f64>())
    };
    let residual =
        |fu1: &[f64], fu2: &[f64], l1: &[f64], l2: &[f64], atv: &[f64], rpri: &[f64], tau: f64| {
            let mut s = rpri.iter().map(|r| r * r).sum::<f64>();
            for j in 0..n {
                let rd1 = l1[j] - l2[j] + atv[j];
                let rd2 = 1.0 - l1[j] - l2[j];
                let rc1 = -l1[j] * fu1[j] - 1.0 / tau;
                let rc2 = -l2[j] * fu2[j] - 1.0 / tau;
                s += rd1 * rd1 + rd2 * rd2 + rc1 * rc1 + rc2 * rc2;
            }
            s.sqrt()
        };

    let mut sdg = gap(&fu1, &fu2, &l1, &l2);
    let mut tau = MU * 2.0 * n as f64 / sdg;
    let mut resnorm = residual(&fu1, &fu2, &l1, &l2, &atv, &rpri, tau);
    let mut iterations = 0;
    let mut converged = false;
    while iterations < opts.max_iter {
        let target = opts.tol * u.iter().sum::<f64>().max(1.0);
        if sdg < target {
            converged = true;
            break;
        }
        iterations += 1;
        let mut w1 = vec![0.0; n];
        let mut w2 = vec![0.0; n];
        let mut sig1 = vec![0.0; n];
        let mut sig2 = vec![0.0; n];
        let mut sigx = vec![0.0; n];
        for j in 0..n {
            w1[j] = -(1.0 / tau) * (-1.0 / fu1[j] + 1.0 / fu2[j]) - atv[j];
            w2[j] = -1.0 - (1.0 / tau) * (1.0 / fu1[j] + 1.0 / fu2[j]);
            sig1[j] = -l1[j] / fu1[j] - l2[j] / fu2[j];
            sig2[j] = l1[j] / fu1[j] - l2[j] / fu2[j];
            // σ1 − σ2²/σ1 without cancellation: with a = −λ1/f1, c = −λ2/f2 it is
            // 4ac / (a + c).
            let (ta, tc) = (-l1[j] / fu1[j], -l2[j] / fu2[j]);
            sigx[j] = 4.0 * ta * tc / (ta + tc);
        }
        // Reduced system (A Σx⁻¹ Aᵀ) dv = −(w3 − A(w1/σx − w2 σ2/(σx σ1))), w3 = −rpri.
        let t: Vec<f64> = (0..n)
            .map(|j| w1[j] / sigx[j] - w2[j] * sig2[j] / (sigx[j] * sig1[j]))
            .collect();
        let at = mul(a.as_ref(), &t);
        let rhs: Vec<f64> = rpri.iter().zip(&at).map(|(r, q)| r + q).collect();
        let h = weighted_gram(
            a.as_ref(),
            &sigx.iter().map(|s| 1.0 / s).collect::<Vec<_>>(),
        );
        let dv = solve_vec(&h, &rhs);
        if dv.iter().any(|d| !d.is_finite()) {
            break;
        }
        let atdv = mul_t(a.as_ref(), &dv);
        let dx: Vec<f64> = (0..n)
            .map(|j| (w1[j] - w2[j] * sig2[j] / sig1[j] - atdv[j]) / sigx[j])
            .collect();
        let adx = mul(a.as_ref(), &dx);
        let du: Vec<f64> = (0..n)
            .map(|j| (w2[j] - sig2[j] * dx[j]) / sig1[j])
            .collect();
        let dl1: Vec<f64> = (0..n)
            .map(|j| (l1[j] / fu1[j]) * (-dx[j] + du[j]) - l1[j] - (1.0 / tau) / fu1[j])
            .collect();
        let dl2: Vec<f64> = (0..n)
            .map(|j| (l2[j] / fu2[j]) * (dx[j] + du[j]) - l2[j] - (1.0 / tau) / fu2[j])
            .collect();

        // Largest step keeping the multipliers positive and the iterate interior.
        let mut s = 1.0f64;
        for j in 0..n {
            if dl1[j] < 0.0 {
                s = s.min(-l1[j] / dl1[j]);
            }
            if dl2[j] < 0.0 {
                s = s.min(-l2[j] / dl2[j]);
            }
            if dx[j] - du[j] > 0.0 {
                s = s.min(-fu1[j] / (dx[j] - du[j]));
            }
            if -dx[j] - du[j] > 0.0 {
                s = s.min(-fu2[j] / (-dx[j] - du[j]));
            }
        }
        s *= 0.99;
        // Backtrack until the residual norm decreases enough.
        let mut accepted = false;
        for _ in 0..32 {
            let step = |v: &[f64], d: &[f64]| -> Vec<f64> {
                v.iter().zip(d).map(|(a, b)| a + s * b).collect()
            };
            let (xp, up, vp, atvp) = (
                step(&x, &dx),
                step(&u, &du),
                step(&v, &dv),
                step(&atv, &atdv),
            );
            let (l1p, l2p) = (step(&l1, &dl1), step(&l2, &dl2));
            let fu1p: Vec<f64> = xp.iter().zip(&up).map(|(x, u)| x - u).collect();
            let fu2p: Vec<f64> = xp.iter().zip(&up).map(|(x, u)| -x - u).collect();
            let rpp = step(&rpri, &adx);
            if residual(&fu1p, &fu2p, &l1p, &l2p, &atvp, &rpp, tau) <= (1.0 - ALPHA * s) * resnorm {
                (x, u, v, atv, l1, l2, fu1, fu2, rpri) =
                    (xp, up, vp, atvp, l1p, l2p, fu1p, fu2p, rpp);
                accepted = true;
                break;
            }
            s *= BETA;
        }
        if !accepted {
            break;
        }
        sdg = gap(&fu1, &fu2, &l1, &l2);
        tau = MU * 2.0 * n as f64 / sdg;
        resnorm = residual(&fu1, &fu2, &l1, &l2, &atv, &rpri, tau);
    }

    // At optimality λ1 − λ2 = −Aᵀv is a subgradient of ‖x‖₁: a dual certificate.
    let nu: Vec<f64> = mul(dual_map.as_ref(), &v).iter().map(|t| -t).collect();
    let polished = if opts.polish {
        polish(theta, y, &x, &nu)
    } else {
        None
    };
    Ok(match polished {
        Some(x) => L1Solution {
            x,
            iterations,
            converged: true,
            certified: true,
        },
        None => L1Solution {
            x,
            iterations,
            converged,
            certified: false,
        },
    })
}

/// `A diag(w) Aᵀ`.
fn weighted_gram(a: MatRef<'_>, w: &[f64]) -> Mat {
    let aw = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] * w[j]);
    &aw * a.transpose()
}

/// Solve the symmetric positive semidefinite system `a x = b`: LU when it is well
/// determined, the pseudo-inverse (minimum-norm solution) when the interior point's
/// scaling has made it numerically singular.
fn solve_vec(a: &Mat, b: &[f64]) -> Vec<f64> {
    let x = solve(a.as_ref(), Mat::from_fn(b.len(), 1, |i, _| b[i]).as_ref());
    let x: Vec<f64> = (0..b.len()).map(|i| x[(i, 0)]).collect();
    let miss = mul(a.as_ref(), &x)
        .iter()
        .zip(b)
        .map(|(p, q)| (p - q).powi(2))
        .sum::<f64>()
        .sqrt();
    if x.iter().all(|v| v.is_finite()) && miss <= 1e-10 * norm(b) {
        return x;
    }
    pinv(a.as_ref()).map_or(x, |ai| mul(ai.as_ref(), b))
}

/// Candidate supports for polishing: the `k` largest `|x_j|`, for the cut points `k`
/// (at most `max_k`) where the sorted magnitudes drop the most, largest drops first.
/// Every candidate is checked by an exact certificate, so trying several is safe.
/// Interior-point iterates separate the support from the zeros by orders of
/// magnitude, but where depends on the problem's scaling and how far it converged.
fn candidate_supports(x: &[f64], max_k: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&i, &j| x[j].abs().total_cmp(&x[i].abs()).then(i.cmp(&j)));
    let mut cuts: Vec<(f64, usize)> = (1..=max_k.min(x.len()))
        .map(|k| {
            let (hi, lo) = (
                x[order[k - 1]].abs(),
                order.get(k).map_or(0.0, |&j| x[j].abs()),
            );
            (if lo > 0.0 { hi / lo } else { f64::INFINITY }, k)
        })
        .collect();
    cuts.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    cuts.into_iter()
        .take(12)
        .map(|(_, k)| {
            let mut support = order[..k].to_vec();
            support.sort_unstable();
            support
        })
        .collect()
}

/// The first candidate support (see [`candidate_supports`]) with an exact, certified
/// solution, trying the interior point's dual `nu` as well as the minimum-norm one.
fn polish(theta: MatRef<'_>, y: &[f64], x: &[f64], nu: &[f64]) -> Option<Vec<f64>> {
    candidate_supports(x, theta.nrows())
        .iter()
        .find_map(|support| certify(theta, y, x, support, nu))
}

/// Exact basis pursuit on `support`, if a dual certificate proves it optimal.
///
/// On support `S` the solution solves `Θ_S s_S = y`. It is optimal if some `ν`
/// satisfies `Θ_Sᵀ ν = sign(s_S)` and `‖Θᵀ ν‖_∞ ≤ 1`. When `S` is smaller than the
/// number of measurements such `ν` form a family; we test the minimum-norm one and the
/// closest one to the interior point's dual estimate `hint`.
fn certify(
    theta: MatRef<'_>,
    y: &[f64],
    x: &[f64],
    support: &[usize],
    hint: &[f64],
) -> Option<Vec<f64>> {
    let (p, k) = (theta.nrows(), support.len());
    if k == 0 || k > p {
        return None;
    }
    let ts = Mat::from_fn(p, k, |i, j| theta[(i, support[j])]);
    let sol = solve_lstsq(ts.as_ref(), Mat::from_fn(p, 1, |i, _| y[i]).as_ref());
    let vals: Vec<f64> = (0..k).map(|j| sol[(j, 0)]).collect();
    // The reduced system must be solved exactly, with the interior point's signs.
    let fit = mul(ts.as_ref(), &vals);
    let miss = fit
        .iter()
        .zip(y)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    if miss > 1e-10 * norm(y)
        || vals
            .iter()
            .zip(support)
            .any(|(v, &j)| v.signum() != x[j].signum() || *v == 0.0)
    {
        return None;
    }
    let signs: Vec<f64> = vals.iter().map(|v| v.signum()).collect();
    let pinv_t = pinv(ts.transpose()).ok()?;
    let min_norm = mul(pinv_t.as_ref(), &signs);
    // The hint, moved the least distance onto {ν : Θ_Sᵀ ν = sign(s_S)}.
    let gap: Vec<f64> = mul_t(ts.as_ref(), hint)
        .iter()
        .zip(&signs)
        .map(|(c, s)| s - c)
        .collect();
    let projected: Vec<f64> = hint
        .iter()
        .zip(mul(pinv_t.as_ref(), &gap))
        .map(|(h, d)| h + d)
        .collect();
    let certifies = |nu: &[f64]| {
        let corr = mul_t(theta, nu);
        let on_support = support
            .iter()
            .zip(&signs)
            .all(|(&j, s)| (corr[j] - s).abs() < 1e-8);
        let max_corr = corr.iter().fold(0.0f64, |m, c| m.max(c.abs()));
        on_support && max_corr <= 1.0 + 1e-9
    };
    if !certifies(&min_norm) && !certifies(&projected) {
        return None;
    }
    let mut out = vec![0.0; x.len()];
    for (&j, &v) in support.iter().zip(&vals) {
        out[j] = v;
    }
    Some(out)
}

/// Basis pursuit denoising by the LASSO homotopy (Osborne, Presnell & Turlach 2000;
/// the LASSO variant of LARS, Efron et al. 2004).
///
/// BPDN's solution is a LASSO solution `min ½‖Θ s − y‖² + λ‖s‖₁` for the `λ` at which
/// `‖Θ s(λ) − y‖ = ε`. The LASSO path `s(λ)` is piecewise linear: on a segment with
/// support `S` and signs `σ`, `s_S = G⁻¹(Θ_Sᵀ y − λσ)` with `G = Θ_SᵀΘ_S`, and the
/// residual norm falls as `λ` decreases. Starting from `λ = ‖Θᵀ y‖_∞`, `s = 0`, each
/// step moves `λ` down to the next breakpoint, where a coefficient enters (its
/// correlation reaches `±λ`) or leaves (it reaches zero), until the residual norm
/// crosses `ε`; the crossing solves a scalar quadratic. Every breakpoint is computed
/// exactly on its support, so the result is optimal to rounding and is certified by
/// the optimality conditions on its final support.
fn denoise(a: MatRef<'_>, b: &[f64], eps: f64, opts: &BpOptions) -> Result<L1Solution> {
    let (p, n) = (a.nrows(), a.ncols());
    let c0 = mul_t(a, b);
    let (j0, c_max) = c0.iter().enumerate().fold((0, 0.0f64), |(bj, bc), (j, c)| {
        if c.abs() > bc { (j, c.abs()) } else { (bj, bc) }
    });
    let mut lambda = c_max;
    let mut support = vec![j0];
    let mut sigma = vec![c0[j0].signum()];
    // The coefficient that just entered (left) cannot leave (re-enter) at the same λ:
    // rounding can otherwise fake a zero-length step.
    let (mut last_in, mut last_out) = (Some(j0), None);
    let mut iterations = 0;
    while iterations < opts.max_iter {
        iterations += 1;
        let k = support.len();
        if k > p {
            break;
        }
        let ts = Mat::from_fn(p, k, |i, j| a[(i, support[j])]);
        let pinv_s = pinv(ts.as_ref())?;
        // s_S(λ) = Θ_S⁺ y − λ G⁻¹σ, with G⁻¹σ = Θ_S⁺ Θ_S⁺ᵀ σ; as λ decreases by γ the
        // coefficients move by γ d and the residual by −γ v.
        let d = mul(pinv_s.as_ref(), &mul_t(pinv_s.as_ref(), &sigma));
        let s_ls = mul(pinv_s.as_ref(), b);
        let s_sup: Vec<f64> = s_ls.iter().zip(&d).map(|(s, d)| s - lambda * d).collect();
        let fit = mul(ts.as_ref(), &s_sup);
        let r: Vec<f64> = b.iter().zip(&fit).map(|(y, f)| y - f).collect();
        let v = mul(ts.as_ref(), &d);
        let (rr, rv, vv) = (dot(&r, &r), dot(&r, &v), dot(&v, &v));

        // Where ‖r − γ v‖ = ε: the smaller root of vv γ² − 2 rv γ + (rr − ε²) = 0.
        let disc = rv * rv - vv * (rr - eps * eps);
        let g_eps = if vv > 0.0 && disc >= 0.0 {
            (rr - eps * eps) / (rv + disc.sqrt())
        } else {
            f64::INFINITY
        };
        // Next coefficient to enter: |c_j − γ a_j| reaches λ − γ.
        let c = mul_t(a, &r);
        let av = mul_t(a, &v);
        let mut g_in = (f64::INFINITY, usize::MAX);
        for j in (0..n).filter(|j| !support.contains(j) && Some(*j) != last_out) {
            for (num, den) in [(lambda - c[j], 1.0 - av[j]), (lambda + c[j], 1.0 + av[j])] {
                let g = num / den;
                if den > 0.0 && g > 1e-12 * lambda && g < g_in.0 {
                    g_in = (g, j);
                }
            }
        }
        // Next coefficient to leave: s_i + γ d_i reaches zero.
        let mut g_out = (f64::INFINITY, usize::MAX);
        for (i, (si, di)) in s_sup.iter().zip(&d).enumerate() {
            let g = -si / di;
            if Some(support[i]) != last_in && g > 1e-12 * lambda && g < g_out.0 {
                g_out = (g, i);
            }
        }
        if g_eps <= g_in.0.min(g_out.0).min(lambda) {
            // The residual reaches ε on this segment: done.
            let lam = lambda - g_eps;
            if let Some(x) = certify_denoise(a, b, eps, &support, &sigma, lam) {
                return Ok(L1Solution {
                    x,
                    iterations,
                    converged: true,
                    certified: true,
                });
            }
            let mut x = vec![0.0; n];
            for (&j, (s, dj)) in support.iter().zip(s_sup.iter().zip(&d)) {
                x[j] = s + g_eps * dj;
            }
            return Ok(L1Solution {
                x,
                iterations,
                converged: true,
                certified: false,
            });
        }
        if g_out.0 < g_in.0 {
            lambda -= g_out.0;
            (last_in, last_out) = (None, Some(support[g_out.1]));
            support.remove(g_out.1);
            sigma.remove(g_out.1);
        } else if g_in.1 != usize::MAX {
            lambda -= g_in.0;
            let j = g_in.1;
            (last_in, last_out) = (Some(j), None);
            let pos = support.partition_point(|&s| s < j);
            support.insert(pos, j);
            sigma.insert(pos, (c[j] - g_in.0 * av[j]).signum());
        } else {
            break;
        }
    }
    Err(Error::InvalidArgument(format!(
        "basis pursuit denoising did not reach ‖Θ s − y‖ = ε within {iterations} homotopy steps"
    )))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The basis pursuit denoising solution on `support` with signs `sigma`, if the
/// optimality conditions certify it.
///
/// With the ball constraint active, the conditions are `Θ_Sᵀ r = λσ`, `‖r‖ = ε` for
/// `r = y − Θ_S s_S`. So `s_S = s_LS − λ G⁻¹σ` (`G = Θ_SᵀΘ_S`), and since the
/// least-squares residual is orthogonal to the range of `Θ_S`,
/// `‖r_LS‖² + λ²‖Θ_S G⁻¹σ‖² = ε²` fixes `λ` (`lambda_hint` from the homotopy is only
/// used as a check). The solution is optimal if its signs are `σ` and
/// `|Θ_jᵀ r| ≤ λ` for every `j`.
fn certify_denoise(
    theta: MatRef<'_>,
    y: &[f64],
    eps: f64,
    support: &[usize],
    sigma: &[f64],
    lambda_hint: f64,
) -> Option<Vec<f64>> {
    let (p, k) = (theta.nrows(), support.len());
    let ts = Mat::from_fn(p, k, |i, j| theta[(i, support[j])]);
    let pinv_s = pinv(ts.as_ref()).ok()?;
    let s_ls = mul(pinv_s.as_ref(), y);
    let w = mul(pinv_s.as_ref(), &mul_t(pinv_s.as_ref(), sigma));
    let r_ls: Vec<f64> = mul(ts.as_ref(), &s_ls)
        .iter()
        .zip(y)
        .map(|(f, y)| y - f)
        .collect();
    let tw = mul(ts.as_ref(), &w);
    let slack = eps * eps - dot(&r_ls, &r_ls);
    let curv = dot(&tw, &tw);
    if slack <= 0.0 || curv <= 0.0 {
        return None;
    }
    let lambda = (slack / curv).sqrt();
    if (lambda - lambda_hint).abs() > 1e-6 * lambda {
        return None;
    }
    let vals: Vec<f64> = s_ls.iter().zip(&w).map(|(s, w)| s - lambda * w).collect();
    if vals
        .iter()
        .zip(sigma)
        .any(|(v, s)| *v == 0.0 || (*v > 0.0) != (*s > 0.0))
    {
        return None;
    }
    let r: Vec<f64> = mul(ts.as_ref(), &vals)
        .iter()
        .zip(y)
        .map(|(f, y)| y - f)
        .collect();
    let corr = mul_t(theta, &r);
    // r is a small difference of large vectors when ε ≪ ‖y‖, so Θᵀr carries an
    // absolute rounding error of order ε_mach ‖y‖ ‖θ_j‖; allow for it.
    let col_norm = (0..theta.ncols())
        .map(|j| theta.col(j).iter().map(|v| v * v).sum::<f64>().sqrt())
        .fold(0.0f64, f64::max);
    let noise = 1e-12 * norm(y) * col_norm;
    let on_support = support
        .iter()
        .zip(sigma)
        .all(|(&j, s)| (corr[j] - lambda * s).abs() <= 1e-8 * lambda + noise);
    let max_corr = corr.iter().fold(0.0f64, |m, c| m.max(c.abs()));
    if !on_support || max_corr > lambda * (1.0 + 1e-9) + noise {
        return None;
    }
    let mut out = vec![0.0; theta.ncols()];
    for (&j, &v) in support.iter().zip(&vals) {
        out[j] = v;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use rand_distr::StandardNormal;

    fn randn(rows: usize, cols: usize, rng: &mut StdRng) -> Mat {
        Mat::from_fn(rows, cols, |_, _| rng.sample::<f64, _>(StandardNormal))
    }

    #[test]
    fn recovers_sparse_vector_exactly() {
        let mut rng = StdRng::seed_from_u64(3);
        let (p, n) = (40, 120);
        let theta = randn(p, n, &mut rng);
        let mut s = vec![0.0; n];
        for (j, v) in [(5, 1.5), (40, -2.0), (77, 0.7), (101, 1.1)] {
            s[j] = v;
        }
        let y = mul(theta.as_ref(), &s);
        let sol = basis_pursuit(theta.as_ref(), &y, 0.0, &BpOptions::default()).unwrap();
        assert!(sol.certified, "expected a certified solution");
        for (a, b) in sol.x.iter().zip(&s) {
            assert_relative_eq!(a, b, epsilon = 1e-10);
        }
    }

    #[test]
    fn repeated_measurements_are_harmless() {
        let mut rng = StdRng::seed_from_u64(5);
        let base = randn(30, 90, &mut rng);
        // Duplicate the first five rows: Θ is rank deficient but consistent.
        let theta = Mat::from_fn(35, 90, |i, j| base[(if i < 30 { i } else { i - 30 }, j)]);
        let mut s = vec![0.0; 90];
        s[3] = 1.0;
        s[50] = -0.5;
        let y = mul(theta.as_ref(), &s);
        let sol = basis_pursuit(theta.as_ref(), &y, 0.0, &BpOptions::default()).unwrap();
        assert!(sol.certified);
        assert_relative_eq!(sol.x[3], 1.0, epsilon = 1e-10);
        let mut bad = y;
        bad[34] += 1.0;
        assert!(basis_pursuit(theta.as_ref(), &bad, 0.0, &BpOptions::default()).is_err());
    }

    #[test]
    fn denoising_satisfies_the_kkt_conditions() {
        let mut rng = StdRng::seed_from_u64(4);
        let theta = randn(20, 50, &mut rng);
        let y: Vec<f64> = (0..20)
            .map(|_| rng.sample::<f64, _>(StandardNormal))
            .collect();
        let eps = 0.5 * norm(&y);
        let sol = basis_pursuit(theta.as_ref(), &y, eps, &BpOptions::default()).unwrap();
        assert!(sol.certified);
        let r: Vec<f64> = mul(theta.as_ref(), &sol.x)
            .iter()
            .zip(&y)
            .map(|(a, b)| b - a)
            .collect();
        // The ball constraint is active at the optimum.
        assert_relative_eq!(norm(&r), eps, max_relative = 1e-12);
        // KKT: Θᵀ r = λ sign(s) on the support and |Θᵀ r| ≤ λ off it.
        let g = mul_t(theta.as_ref(), &r);
        let big: Vec<usize> = (0..50).filter(|&j| sol.x[j] != 0.0).collect();
        let lambda = g[big[0]] / sol.x[big[0]].signum();
        for (j, gj) in g.iter().enumerate() {
            if big.contains(&j) {
                assert_relative_eq!(*gj, lambda * sol.x[j].signum(), max_relative = 1e-10);
            } else {
                assert!(gj.abs() <= lambda * (1.0 + 1e-9));
            }
        }
        // Tighter constraint, larger L1 norm.
        let tight = basis_pursuit(theta.as_ref(), &y, 0.1 * eps, &BpOptions::default()).unwrap();
        let l1 = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
        assert!(l1(&tight.x) > l1(&sol.x));
    }
}
