//! Frequency-domain analysis: Bode data, gain/phase margins and the H∞ norm
//! (Brunton & Kutz, Sec. 8.8).
//!
//! The SISO tools are generic over [`SisoResponse`], so they work for a
//! [`TransferFunction`], for a closure such as `|s| k.eval(s) * p.eval(s)` (a loop
//! made of several pieces), or for one channel of a [`StateSpace`] via
//! [`StateSpace::eval`].

use faer::linalg::solvers::Solve;

use skeg_lab_core::grid::logspace;
use skeg_lab_core::linalg::eigenvalues;
use skeg_lab_core::{C64, Mat, Result};

/// Complex dense matrix.
type CMat = faer::Mat<C64>;

use crate::{Discrete, StateSpace, TransferFunction};

/// Bisection / golden-section iterations when refining a grid estimate; enough
/// to reach round-off on any grid of practical spacing.
const REFINE_ITERS: usize = 80;

/// A SISO system that can be evaluated at a complex frequency `s`.
pub trait SisoResponse {
    /// `G(s)`.
    fn eval(&self, s: C64) -> C64;

    /// Frequency response `G(iω)`.
    fn freq(&self, omega: f64) -> C64 {
        self.eval(C64::new(0.0, omega))
    }
}

impl SisoResponse for TransferFunction {
    fn eval(&self, s: C64) -> C64 {
        Self::eval(self, s)
    }
}

impl<F: Fn(C64) -> C64> SisoResponse for F {
    fn eval(&self, s: C64) -> C64 {
        self(s)
    }
}

impl StateSpace {
    /// Transfer matrix `C (sI − A)⁻¹ B + D` at one complex point (`p × q`).
    pub fn eval(&self, s: C64) -> CMat {
        transfer_matrix(&self.a, &self.b, &self.c, &self.d, s)
    }
}

impl Discrete {
    /// Transfer matrix `C (zI − A)⁻¹ B + D` at one complex point (`p × q`);
    /// the frequency response at `ω` is `eval(e^{iω dt})`.
    pub fn eval(&self, z: C64) -> CMat {
        transfer_matrix(&self.a, &self.b, &self.c, &self.d, z)
    }
}

/// `C (sI − A)⁻¹ B + D` by one complex LU solve.
fn transfer_matrix(a: &Mat, b: &Mat, c: &Mat, d: &Mat, s: C64) -> CMat {
    let n = a.nrows();
    let complex = |m: &Mat| CMat::from_fn(m.nrows(), m.ncols(), |i, j| C64::new(m[(i, j)], 0.0));
    let si_a = CMat::from_fn(n, n, |i, j| {
        let diag = if i == j { s } else { C64::new(0.0, 0.0) };
        diag - C64::new(a[(i, j)], 0.0)
    });
    let x = si_a.partial_piv_lu().solve(complex(b));
    complex(c) * x + complex(d)
}

/// Bode data on a frequency grid.
#[derive(Clone, Debug)]
pub struct Bode {
    /// Frequencies `ω` (rad/s).
    pub omega: Vec<f64>,
    /// `|G(iω)|`.
    pub magnitude: Vec<f64>,
    /// `20 log₁₀ |G(iω)|`.
    pub mag_db: Vec<f64>,
    /// `∠G(iω)` in degrees, unwrapped along the grid (see [`unwrap_deg`]).
    pub phase_deg: Vec<f64>,
}

/// Magnitude and phase of `g` on the grid `omega` (like MATLAB's
/// `[mag, phase] = bode(G, w)`).
///
/// The phase starts on the principal branch `(−180°, 180°]` at `omega[0]`, so a
/// type-`k` system (`k` poles at the origin) starts at `−90k° mod 360°` rather
/// than MATLAB's `−90k°`.
pub fn bode(g: &impl SisoResponse, omega: &[f64]) -> Bode {
    let resp: Vec<C64> = omega.iter().map(|&w| g.freq(w)).collect();
    let magnitude: Vec<f64> = resp.iter().map(|z| z.norm()).collect();
    let phase: Vec<f64> = resp.iter().map(|z| z.arg().to_degrees()).collect();
    Bode {
        omega: omega.to_vec(),
        mag_db: magnitude.iter().map(|m| 20.0 * m.log10()).collect(),
        magnitude,
        phase_deg: unwrap_deg(&phase),
    }
}

/// Remove 360° jumps from a phase sequence (like `numpy.unwrap` in degrees).
pub fn unwrap_deg(phase: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(phase.len());
    let mut offset = 0.0_f64;
    for (k, &p) in phase.iter().enumerate() {
        if k > 0 {
            let step: f64 = p + offset - out[k - 1];
            offset -= 360.0 * (step / 360.0).round();
        }
        out.push(p + offset);
    }
    out
}

/// One frequency where a margin is measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crossing {
    /// Frequency `ω` (rad/s).
    pub omega: f64,
    /// Margin value there (units depend on the margin).
    pub value: f64,
}

/// Classical stability margins of a loop transfer function `L(s)`, for unity
/// negative feedback. See [`margins`].
#[derive(Clone, Debug)]
pub struct Margins {
    /// Gain crossovers (`|L(iω)| = 1`), each with its phase margin
    /// `180° + ∠L(iω)` in degrees, wrapped to `(−180°, 180°]`.
    pub gain_crossovers: Vec<Crossing>,
    /// Phase crossovers (`∠L(iω) = −180°`, i.e. `L(iω)` on the negative real
    /// axis), each with its gain margin `1/|L(iω)|` as a ratio.
    pub phase_crossovers: Vec<Crossing>,
    /// Stability margin: the distance `min |1 + L(iω)|` from the Nyquist plot
    /// to the critical point `−1`, and where it occurs.
    pub stability: Crossing,
}

impl Margins {
    /// The phase margin closest to zero over all gain crossovers (degrees), if
    /// `|L|` crosses one on the grid: the smallest phase change that puts the
    /// Nyquist curve through `−1`. Same choice as python-control's
    /// `stability_margins`.
    pub fn phase_margin(&self) -> Option<Crossing> {
        self.gain_crossovers
            .iter()
            .copied()
            .min_by(|a, b| a.value.abs().total_cmp(&b.value.abs()))
    }

    /// The gain margin closest to one (smallest `|ln GM|`) over all phase
    /// crossovers, if the phase reaches −180° on the grid. A value below one
    /// means the loop gain must be *reduced* by that factor to reach
    /// instability, as for open-loop unstable plants. Same choice as
    /// python-control's `stability_margins`.
    pub fn gain_margin(&self) -> Option<Crossing> {
        self.phase_crossovers
            .iter()
            .copied()
            .min_by(|a, b| a.value.ln().abs().total_cmp(&b.value.ln().abs()))
    }
}

/// Gain, phase and stability margins of the loop `l` (like MATLAB's
/// `allmargin`), found by scanning the grid `omega` (increasing, positive) for
/// sign changes and refining each by bisection in `log ω`.
///
/// Crossings between grid points closer together than the grid spacing can be
/// missed; use a dense log-spaced grid that covers the loop's dynamics.
///
/// # Panics
///
/// If `omega` has fewer than two points.
pub fn margins(l: &impl SisoResponse, omega: &[f64]) -> Margins {
    assert!(omega.len() >= 2, "margins: need at least two frequencies");
    let excess_gain = |w: f64| l.freq(w).norm() - 1.0;
    let imag = |w: f64| l.freq(w).im;

    let gain_crossovers = sign_changes(omega, excess_gain)
        .map(|w| {
            let pm = 180.0 + l.freq(w).arg().to_degrees();
            Crossing {
                omega: w,
                value: wrap_deg(pm),
            }
        })
        .collect();
    let phase_crossovers = sign_changes(omega, imag)
        .filter_map(|w| {
            let z = l.freq(w);
            (z.re < 0.0).then(|| Crossing {
                omega: w,
                value: -1.0 / z.re,
            })
        })
        .collect();
    let stability = minimize_on_grid(omega, |w| (l.freq(w) + C64::new(1.0, 0.0)).norm());
    Margins {
        gain_crossovers,
        phase_crossovers,
        stability,
    }
}

/// Peak gain `max_ω |g(iω)|` over the grid, refined around the best sample.
/// For a stable `g` with a grid that covers its resonances this is the H∞ norm
/// (Eq. 8.82); [`hinf_norm`] computes it for a [`StateSpace`] without a grid.
///
/// # Panics
///
/// If `omega` is empty.
pub fn peak_gain(g: &impl SisoResponse, omega: &[f64]) -> Crossing {
    let neg = minimize_on_grid(omega, |w| -g.freq(w).norm());
    Crossing {
        omega: neg.omega,
        value: -neg.value,
    }
}

/// H∞ norm `‖G‖∞ = sup_ω σ_max(G(iω))` of a (possibly MIMO) model (Eq. 8.82),
/// like MATLAB's `norm(sys, Inf)`. Returns `+∞` when `A` is not stable.
///
/// Uses the two-step algorithm of Boyd & Balakrishnan (1990) and Bruinsma &
/// Steinbuch (1990). `γ` is a singular value of some `G(iω)` exactly when
///
/// ```text
/// H(γ) = [ A + B R⁻¹DᵀC        B R⁻¹ Bᵀ       ]     R = γ²I − DᵀD
///        [ −Cᵀ(I + D R⁻¹Dᵀ)C   −(A + B R⁻¹DᵀC)ᵀ ]
/// ```
///
/// has the eigenvalue `iω`. Starting from a lower bound `γ_lb` (the largest
/// `σ_max` on a grid), each step computes the imaginary eigenvalues of
/// `H((1 + 10⁻⁹) γ_lb)` and evaluates `σ_max` at the midpoints between them,
/// which raises `γ_lb`; when no imaginary eigenvalues remain, `γ_lb` is within
/// `10⁻⁹` of the norm. The returned value is always an attained `σ_max(G(iω))`,
/// so round-off in the eigenvalues (which grows with `‖B‖‖C‖ / ‖G‖∞`, e.g. for
/// the error of a very accurate reduced model) can cost extra iterations but
/// never overestimates the norm.
///
/// # Errors
///
/// [`Error::Eigen`](skeg_lab_core::Error) or [`Error::Svd`](skeg_lab_core::Error) if a
/// decomposition fails.
pub fn hinf_norm(sys: &StateSpace) -> Result<f64> {
    let poles = sys.poles()?;
    if poles.iter().any(|p| p.re >= 0.0) {
        return Ok(f64::INFINITY);
    }
    let sigma_at = |w: f64| -> Result<f64> {
        Ok(sys
            .eval(C64::new(0.0, w))
            .singular_values()?
            .into_iter()
            .fold(0.0, f64::max))
    };
    // Initial lower bound: ω = ∞ (D), DC, and a log grid spanning the poles.
    let mags: Vec<f64> = poles.iter().map(|p| p.norm().max(1e-6)).collect();
    let lo_w = mags.iter().copied().fold(f64::INFINITY, f64::min) / 100.0;
    let hi_w = mags.iter().copied().fold(0.0, f64::max) * 100.0;
    let d = CMat::from_fn(sys.d.nrows(), sys.d.ncols(), |i, j| {
        C64::new(sys.d[(i, j)], 0.0)
    });
    let mut lb = d.singular_values()?.into_iter().fold(0.0, f64::max);
    let mut best_w = f64::INFINITY;
    for w in std::iter::once(0.0).chain(logspace(lo_w.log10(), hi_w.log10(), 400)) {
        let s = sigma_at(w)?;
        if s > lb {
            (lb, best_w) = (s, w);
        }
    }
    if lb == 0.0 {
        return Ok(0.0);
    }
    for _ in 0..50 {
        let mut omegas = imaginary_axis_frequencies(sys, lb * (1.0 + 1e-9))?;
        if omegas.is_empty() {
            break;
        }
        omegas.push(best_w.min(hi_w * 1e3));
        omegas.sort_by(f64::total_cmp);
        let mut improved = false;
        for w in omegas
            .windows(2)
            .map(|p| 0.5 * (p[0] + p[1]))
            .chain(omegas.iter().copied())
        {
            let s = sigma_at(w)?;
            if s > lb * (1.0 + 1e-12) {
                (lb, best_w, improved) = (s, w, true);
            }
        }
        if !improved {
            break; // only spurious (round-off) imaginary eigenvalues remain
        }
    }
    Ok(lb)
}

/// Frequencies `ω ≥ 0` where the Hamiltonian `H(γ)` of [`hinf_norm`] has an
/// eigenvalue `iω` (to round-off). Requires `γ > σ_max(D)`.
fn imaginary_axis_frequencies(sys: &StateSpace, gamma: f64) -> Result<Vec<f64>> {
    let (n, q, p) = (sys.n_states(), sys.n_inputs(), sys.n_outputs());
    let (a, b, c, d) = (&sys.a, &sys.b, &sys.c, &sys.d);
    let r = Mat::identity(q, q) * faer::Scale(gamma * gamma) - d.transpose() * d;
    let r_inv = skeg_lab_core::linalg::inv(r.as_ref());
    let a_h = a + b * &r_inv * d.transpose() * c;
    let g = b * &r_inv * b.transpose();
    let h = -(c.transpose() * (Mat::identity(p, p) + d * &r_inv * d.transpose()) * c);
    let ham = Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => a_h[(i, j)],
        (true, false) => g[(i, j - n)],
        (false, true) => h[(i - n, j)],
        (false, false) => -a_h[(j - n, i - n)],
    });
    let scale = ham.norm_l2();
    Ok(eigenvalues(ham.as_ref())?
        .iter()
        .filter(|l| l.im >= 0.0 && l.re.abs() <= 1e-8 * scale.max(1.0))
        .map(|l| l.im)
        .collect())
}

/// Wrap an angle in degrees to `(−180°, 180°]`.
fn wrap_deg(x: f64) -> f64 {
    let y = x.rem_euclid(360.0);
    if y > 180.0 { y - 360.0 } else { y }
}

/// Roots of `f` between consecutive grid points where it changes sign, each
/// refined by bisection in `log ω`.
fn sign_changes(omega: &[f64], f: impl Fn(f64) -> f64) -> impl Iterator<Item = f64> {
    let values: Vec<f64> = omega.iter().map(|&w| f(w)).collect();
    let brackets: Vec<(f64, f64)> = omega
        .windows(2)
        .zip(values.windows(2))
        .filter(|(_, v)| v[0] == 0.0 || (v[0].signum() != v[1].signum() && v[1] != 0.0))
        .map(|(w, _)| (w[0], w[1]))
        .collect();
    brackets
        .into_iter()
        .map(move |(lo, hi)| bisect_log(&f, lo, hi))
}

/// Root of `f` in `[lo, hi]` (opposite signs at the ends), bisecting in `log ω`
/// (arithmetic bisection when `lo` is zero).
fn bisect_log(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let f_lo = f(lo);
    if f_lo == 0.0 {
        return lo;
    }
    for _ in 0..REFINE_ITERS {
        let mid = if lo > 0.0 {
            (lo * hi).sqrt()
        } else {
            0.5 * (lo + hi)
        };
        if f(mid).signum() == f_lo.signum() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Minimum of `f` over the grid, refined by golden-section search between the
/// neighbours of the best sample.
fn minimize_on_grid(omega: &[f64], f: impl Fn(f64) -> f64) -> Crossing {
    assert!(!omega.is_empty(), "empty frequency grid");
    let (k, _) = omega
        .iter()
        .map(|&w| f(w))
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("grid is non-empty");
    let (mut a, mut b) = (
        omega[k.saturating_sub(1)],
        omega[(k + 1).min(omega.len() - 1)],
    );
    let inv_phi = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..REFINE_ITERS {
        let c = b - inv_phi * (b - a);
        let d = a + inv_phi * (b - a);
        if f(c) < f(d) {
            b = d;
        } else {
            a = c;
        }
    }
    let refined = 0.5 * (a + b);
    let best = if f(refined) <= f(omega[k]) {
        refined
    } else {
        omega[k]
    };
    Crossing {
        omega: best,
        value: f(best),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn tf(num: &[f64], den: &[f64]) -> TransferFunction {
        TransferFunction::new(num, den).unwrap()
    }

    #[test]
    fn unwrap_removes_jumps() {
        let p = unwrap_deg(&[170.0, -170.0, -150.0, 179.0]);
        assert_eq!(p, vec![170.0, 190.0, 210.0, 179.0]);
    }

    #[test]
    fn second_order_bode() {
        // G = 1/(s²+s+2): |G(0)| = 1/2, phase → −180° at high frequency.
        let g = tf(&[1.0], &[1.0, 1.0, 2.0]);
        let b = bode(&g, &logspace(-3.0, 3.0, 601));
        assert_relative_eq!(b.magnitude[0], 0.5, epsilon = 1e-6);
        assert_relative_eq!(b.mag_db[0], -6.0206, epsilon = 1e-3);
        assert_relative_eq!(*b.phase_deg.last().unwrap(), -180.0, epsilon = 0.1);
        assert!(b.phase_deg.windows(2).all(|w| w[1] <= w[0] + 1e-12));
    }

    #[test]
    fn peak_gain_of_resonance() {
        // |G(iω)|² = 1/((2−ω²)² + ω²), maximal at ω² = 3/2 with |G| = 1/√1.75.
        let g = tf(&[1.0], &[1.0, 1.0, 2.0]);
        let pk = peak_gain(&g, &logspace(-2.0, 2.0, 200));
        assert_relative_eq!(pk.omega, 1.5f64.sqrt(), epsilon = 1e-7);
        assert_relative_eq!(pk.value, 1.0 / 1.75f64.sqrt(), epsilon = 1e-12);
        let hinf = hinf_norm(&g.to_ss().unwrap()).unwrap();
        assert_relative_eq!(hinf, 1.0 / 1.75f64.sqrt(), max_relative = 1e-9);
    }

    #[test]
    fn hinf_with_feedthrough_and_unstable() {
        // (s+2)/(s+1): |G|² = (ω²+4)/(ω²+1), largest at DC where it is 2.
        let g = tf(&[1.0, 2.0], &[1.0, 1.0]);
        assert_relative_eq!(
            hinf_norm(&g.to_ss().unwrap()).unwrap(),
            2.0,
            max_relative = 1e-9
        );
        let unstable = tf(&[1.0], &[1.0, -1.0]);
        assert!(hinf_norm(&unstable.to_ss().unwrap()).unwrap().is_infinite());
    }

    #[test]
    fn margins_of_third_order_loop() {
        // L = 4/(s+1)³: phase −180° where ω = √3, |L| = 4/8 there → GM = 2.
        // |L| = 1 where (1+ω²)^{3/2} = 4 → ω = √(4^{2/3} − 1); PM = 180 − 3 atan ω.
        let l = tf(&[4.0], &[1.0, 3.0, 3.0, 1.0]);
        let m = margins(&l, &logspace(-2.0, 2.0, 400));
        let gm = m.gain_margin().unwrap();
        assert_relative_eq!(gm.omega, 3f64.sqrt(), epsilon = 1e-9);
        assert_relative_eq!(gm.value, 2.0, epsilon = 1e-9);
        let wc = (4f64.powf(2.0 / 3.0) - 1.0).sqrt();
        let pm = m.phase_margin().unwrap();
        assert_relative_eq!(pm.omega, wc, epsilon = 1e-9);
        assert_relative_eq!(
            pm.value,
            180.0 - 3.0 * wc.atan().to_degrees(),
            epsilon = 1e-7
        );
        assert!(m.stability.value > 0.0 && m.stability.value < 1.0);
    }

    #[test]
    fn closures_and_state_space_agree() {
        let g = tf(&[1.0], &[1.0, 1.0, 2.0]);
        let sys = g.to_ss().unwrap();
        let via_ss = |s: C64| sys.eval(s)[(0, 0)];
        for w in [0.1, 1.0, 10.0] {
            let (a, b) = (g.freq(w), via_ss.freq(w));
            assert_relative_eq!(a.re, b.re, epsilon = 1e-12);
            assert_relative_eq!(a.im, b.im, epsilon = 1e-12);
        }
    }
}
