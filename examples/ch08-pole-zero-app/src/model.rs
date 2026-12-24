//! The plant the user builds from poles and zeros, and everything the app derives
//! from it: open- and closed-loop step responses, the root locus, Bode data and
//! stability margins.
//!
//! The plant is `G(s) = K ∏(s − zᵢ) / ∏(s − pᵢ)`. The loop is unity negative
//! feedback around `k G(s)`, so the closed loop is `T = k G / (1 + k G)` and its
//! poles are the roots of `den(s) + k K num(s)`.

use skeg_lab::control::{Margins, TransferFunction, margins, step};
use skeg_lab::core::C64;
use skeg_lab::core::grid::logspace;

/// Most poles (counting a conjugate pair as two) the editor allows.
pub const MAX_ORDER: usize = 8;
/// Samples in a step response.
const STEP_SAMPLES: usize = 800;
/// Gains in the root-locus sweep.
const LOCUS_SAMPLES: usize = 600;
/// Points on the Bode frequency grid.
const BODE_SAMPLES: usize = 600;
/// An unstable response is cut once it exceeds this multiple of the larger of
/// one and the stable steady-state values, so it does not swamp the plot.
const BLOWUP: f64 = 10.0;
/// Real parts closer to zero than this count as marginally stable.
const MARGINAL: f64 = 1e-9;

/// Whether a [`Root`] is a pole or a zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Root of the denominator.
    Pole,
    /// Root of the numerator.
    Zero,
}

/// One real root, or one complex-conjugate pair `re ± i·im`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Root {
    /// Pole or zero.
    pub kind: Kind,
    /// Real part.
    pub re: f64,
    /// Imaginary part of the upper root of a pair (`≥ 0`); always `0` for a real root.
    pub im: f64,
    /// A conjugate pair (order two), else a single real root.
    pub pair: bool,
}

impl Root {
    /// A real pole at `re`.
    pub fn pole(re: f64) -> Self {
        Self {
            kind: Kind::Pole,
            re,
            im: 0.0,
            pair: false,
        }
    }

    /// A real zero at `re`.
    pub fn zero(re: f64) -> Self {
        Self {
            kind: Kind::Zero,
            ..Self::pole(re)
        }
    }

    /// A pole pair at `re ± i·im`.
    pub fn pole_pair(re: f64, im: f64) -> Self {
        Self {
            im: im.abs(),
            pair: true,
            ..Self::pole(re)
        }
    }

    /// A zero pair at `re ± i·im`.
    pub fn zero_pair(re: f64, im: f64) -> Self {
        Self {
            kind: Kind::Zero,
            ..Self::pole_pair(re, im)
        }
    }

    /// Number of roots this entry stands for (1 or 2).
    pub fn order(&self) -> usize {
        if self.pair { 2 } else { 1 }
    }

    /// The roots as complex numbers (upper root first for a pair).
    pub fn values(&self) -> Vec<C64> {
        let upper = C64::new(self.re, self.im);
        if self.pair {
            vec![upper, upper.conj()]
        } else {
            vec![upper]
        }
    }

    /// Monic factor: `s − re`, or `s² − 2 re s + re² + im²` for a pair.
    fn factor(&self) -> Vec<f64> {
        if self.pair {
            vec![1.0, -2.0 * self.re, self.re * self.re + self.im * self.im]
        } else {
            vec![1.0, -self.re]
        }
    }
}

/// The plant `G(s) = K ∏(s − zᵢ) / ∏(s − pᵢ)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Plant {
    /// Poles and zeros.
    pub roots: Vec<Root>,
    /// Pick `|K|` so that `|G(0)| = 1`, when that is possible.
    pub normalize_dc: bool,
    /// With `normalize_dc`, use `K < 0`. The sign is a modelling choice the
    /// magnitude cannot fix: a right-half-plane zero is usually written `(1 − s)`
    /// (negative `K`, so `G(0) > 0`), an unstable pole `1/(s − 1)` (positive `K`,
    /// so `G(0) < 0`), and the sign decides which way positive feedback gain moves
    /// the closed-loop poles.
    pub negative: bool,
    /// `K` when it is not normalized.
    pub gain: f64,
}

impl Plant {
    /// Plant from roots, with `K > 0` scaled so that `|G(0)| = 1` where possible.
    pub fn new(roots: Vec<Root>) -> Self {
        Self {
            roots,
            normalize_dc: true,
            negative: false,
            gain: 1.0,
        }
    }

    /// The same plant with `K < 0`.
    #[must_use]
    pub fn negated(self) -> Self {
        Self {
            negative: true,
            ..self
        }
    }

    /// Number of poles (or zeros), counting a pair as two.
    pub fn count(&self, kind: Kind) -> usize {
        self.roots
            .iter()
            .filter(|r| r.kind == kind)
            .map(Root::order)
            .sum()
    }

    /// Monic polynomial with the roots of one kind, highest power first.
    pub fn monic(&self, kind: Kind) -> Vec<f64> {
        self.roots
            .iter()
            .filter(|r| r.kind == kind)
            .fold(vec![1.0], |p, r| poly_mul(&p, &r.factor()))
    }

    /// All roots of one kind as complex numbers.
    pub fn values(&self, kind: Kind) -> Vec<C64> {
        self.roots
            .iter()
            .filter(|r| r.kind == kind)
            .flat_map(Root::values)
            .collect()
    }

    /// `|G(0)|` can be made one: no pole or zero at the origin.
    pub fn dc_normalizable(&self) -> bool {
        let at_zero = |kind| poly_eval_zero(&self.monic(kind)).abs() < 1e-12;
        !at_zero(Kind::Pole) && !at_zero(Kind::Zero)
    }

    /// The gain `K` actually used.
    pub fn effective_gain(&self) -> f64 {
        if self.normalize_dc && self.dc_normalizable() {
            let magnitude = (poly_eval_zero(&self.monic(Kind::Pole))
                / poly_eval_zero(&self.monic(Kind::Zero)))
            .abs();
            if self.negative { -magnitude } else { magnitude }
        } else {
            self.gain
        }
    }

    /// At least one pole and no more zeros than poles, so a step response exists.
    pub fn is_valid(&self) -> bool {
        let poles = self.count(Kind::Pole);
        poles >= 1 && self.count(Kind::Zero) <= poles && poles <= MAX_ORDER
    }

    /// Why [`Plant::is_valid`] would fail after replacing the roots with `roots`,
    /// or `None` if that change is allowed.
    pub fn check_change(&self, roots: Vec<Root>) -> Option<&'static str> {
        let candidate = Self {
            roots,
            ..self.clone()
        };
        let poles = candidate.count(Kind::Pole);
        if poles == 0 {
            Some("Keep at least one pole.")
        } else if poles > MAX_ORDER {
            Some("That is the most poles this playground handles.")
        } else if candidate.count(Kind::Zero) > poles {
            Some(
                "A plant with more zeros than poles has no step response: \
                 add a pole first.",
            )
        } else {
            None
        }
    }

    /// `G(s)`.
    ///
    /// # Errors
    ///
    /// If a coefficient is not finite.
    pub fn transfer_function(&self) -> skeg_lab::Result<TransferFunction> {
        let k = self.effective_gain();
        let num: Vec<f64> = self.monic(Kind::Zero).iter().map(|c| k * c).collect();
        TransferFunction::new(&num, &self.monic(Kind::Pole))
    }
}

/// Step-response characteristics of a stable system.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepInfo {
    /// Steady-state value `G(0)`.
    pub final_value: f64,
    /// Peak overshoot past the final value, in percent of it.
    pub overshoot_pct: f64,
    /// Largest excursion in the wrong direction before rising, in percent of the
    /// final value (non-minimum-phase undershoot).
    pub undershoot_pct: f64,
    /// Time from 10 % to 90 % of the final value.
    pub rise_time: Option<f64>,
    /// Time after which the response stays within 2 % of the final value.
    pub settling_time: Option<f64>,
}

/// Natural frequency and damping of a pole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mode {
    /// The pole.
    pub pole: C64,
    /// Natural frequency `|p|`.
    pub omega_n: f64,
    /// Damping ratio `−Re p / |p|`.
    pub zeta: f64,
}

impl Mode {
    fn of(pole: C64) -> Self {
        let omega_n = pole.norm();
        let zeta = if omega_n > 0.0 {
            -pole.re / omega_n
        } else {
            1.0
        };
        Self {
            pole,
            omega_n,
            zeta,
        }
    }
}

/// A step response on a shared time grid.
#[derive(Clone, Debug, Default)]
pub struct Response {
    /// Output samples; shorter than the time grid if cut off for blowing up.
    pub y: Vec<f64>,
    /// Characteristics, for a stable system.
    pub info: Option<StepInfo>,
}

/// Bode data of the loop `L(iω) = k G(iω)`, with `log10 ω` as the abscissa.
#[derive(Clone, Debug, Default)]
pub struct BodeData {
    /// `log10 ω`.
    pub log_omega: Vec<f64>,
    /// `20 log10 |L|`.
    pub mag_db: Vec<f64>,
    /// Unwrapped phase of `L` in degrees.
    pub phase_deg: Vec<f64>,
}

/// Everything the app draws, computed from a [`Plant`] and a feedback gain.
#[derive(Clone, Debug)]
pub struct Analysis {
    /// `G(s)`.
    pub g: TransferFunction,
    /// The gain `K` in `G`.
    pub plant_gain: f64,
    /// Feedback gain `k`.
    pub k: f64,
    /// Plant poles.
    pub open_poles: Vec<C64>,
    /// Plant zeros.
    pub open_zeros: Vec<C64>,
    /// Closed-loop poles, roots of `den + k K num`.
    pub closed_poles: Vec<C64>,
    /// Root-locus branches for `k` from 0 to large, as `[re, im]` polylines.
    pub locus: Vec<Vec<[f64; 2]>>,
    /// Time grid shared by both step responses.
    pub t: Vec<f64>,
    /// Step response of `G`.
    pub open_step: Response,
    /// Step response of `T = k G / (1 + k G)`.
    pub closed_step: Response,
    /// Slowest closed-loop pole, if any.
    pub dominant: Option<Mode>,
    /// Bode data of `k G`.
    pub bode: BodeData,
    /// Gain, phase and stability margins of `k G`.
    pub margins: Margins,
}

impl Analysis {
    /// Analyse `plant` under unity negative feedback with gain `k`.
    ///
    /// # Errors
    ///
    /// If the plant is not [valid](Plant::is_valid) or a polynomial root solve fails.
    pub fn new(plant: &Plant, k: f64) -> skeg_lab::Result<Self> {
        if !plant.is_valid() {
            return Err(skeg_lab::Error::InvalidArgument("invalid plant".into()));
        }
        let g = plant.transfer_function()?;
        let plant_gain = plant.effective_gain();
        let num = g.num().to_vec();
        let den = g.den().to_vec();
        let t_cl = closed_loop(&num, &den, k)?;
        let closed_poles = sorted(t_cl.poles()?);
        let open_poles = plant.values(Kind::Pole);
        let open_zeros = plant.values(Kind::Zero);

        let mut all_poles = open_poles.clone();
        all_poles.extend_from_slice(&closed_poles);
        let horizon = horizon(&all_poles);
        let dt = horizon / (STEP_SAMPLES - 1) as f64;
        let t: Vec<f64> = (0..STEP_SAMPLES).map(|i| i as f64 * dt).collect();
        let open_y = step_samples(&g, dt)?;
        let closed_y = step_samples(&t_cl, dt)?;
        let open_info = step_info(&g, &open_poles, &t, &open_y);
        let closed_info = step_info(&t_cl, &closed_poles, &t, &closed_y);
        let scale = [open_info, closed_info]
            .iter()
            .flatten()
            .map(|i| i.final_value.abs())
            .fold(1.0, f64::max);
        let open_step = Response {
            y: cut_blowup(open_y, BLOWUP * scale),
            info: open_info,
        };
        let closed_step = Response {
            y: cut_blowup(closed_y, BLOWUP * scale),
            info: closed_info,
        };

        let dominant = closed_poles
            .iter()
            .copied()
            .max_by(|a, b| a.re.total_cmp(&b.re))
            .map(Mode::of);
        let locus = root_locus(
            &plant.monic(Kind::Pole),
            &plant.monic(Kind::Zero),
            plant_gain,
        )?;
        let (bode, margins) = loop_frequency_response(&g, k, &open_poles, &open_zeros);
        Ok(Self {
            g,
            plant_gain,
            k,
            open_poles,
            open_zeros,
            closed_poles,
            locus,
            t,
            open_step,
            closed_step,
            dominant,
            bode,
            margins,
        })
    }

    /// All closed-loop poles in the open left half-plane.
    pub fn closed_loop_stable(&self) -> bool {
        self.closed_poles.iter().all(|p| p.re < -MARGINAL)
    }

    /// All plant poles in the open left half-plane.
    pub fn open_loop_stable(&self) -> bool {
        self.open_poles.iter().all(|p| p.re < -MARGINAL)
    }
}

/// `T = k num / (den + k num)`.
fn closed_loop(num: &[f64], den: &[f64], k: f64) -> skeg_lab::Result<TransferFunction> {
    let knum: Vec<f64> = num.iter().map(|c| k * c).collect();
    TransferFunction::new(&knum, &poly_add(den, &knum))
}

/// Unit-step response sampled every `dt`, `STEP_SAMPLES` samples from rest.
fn step_samples(g: &TransferFunction, dt: f64) -> skeg_lab::Result<Vec<f64>> {
    Ok(step(&g.to_ss()?, 0, dt, STEP_SAMPLES)?.output(0))
}

/// Time span long enough to see the slowest stable pole settle (8 time
/// constants), shortened if an unstable pole would blow up much sooner.
fn horizon(poles: &[C64]) -> f64 {
    let slowest_decay = poles
        .iter()
        .filter(|p| p.re < -MARGINAL)
        .map(|p| -p.re)
        .fold(f64::INFINITY, f64::min);
    let fastest_growth = poles
        .iter()
        .filter(|p| p.re > MARGINAL)
        .map(|p| p.re)
        .fold(0.0, f64::max);
    let mut t = if slowest_decay.is_finite() {
        8.0 / slowest_decay
    } else {
        20.0
    };
    if fastest_growth > 0.0 && !slowest_decay.is_finite() {
        t = t.min(6.0 / fastest_growth);
    }
    // Show a few periods of the slowest oscillation even when it decays fast.
    let slowest_osc = poles
        .iter()
        .filter(|p| p.im.abs() > MARGINAL)
        .map(|p| p.im.abs())
        .fold(f64::INFINITY, f64::min);
    if slowest_osc.is_finite() {
        t = t.max((2.0 * std::f64::consts::TAU / slowest_osc).min(t * 3.0));
    }
    t.clamp(0.05, 500.0)
}

/// Keep samples up to the first one larger than `limit` in magnitude.
fn cut_blowup(mut y: Vec<f64>, limit: f64) -> Vec<f64> {
    if let Some(i) = y.iter().position(|v| !v.is_finite() || v.abs() > limit) {
        y.truncate(i + 1);
    }
    y
}

/// Characteristics of a step response, if the system is stable.
fn step_info(g: &TransferFunction, poles: &[C64], t: &[f64], y: &[f64]) -> Option<StepInfo> {
    if poles.iter().any(|p| p.re >= -MARGINAL) {
        return None;
    }
    let final_value = g.eval(C64::new(0.0, 0.0)).re;
    if final_value.abs() < 1e-12 || !final_value.is_finite() {
        return None;
    }
    let normalized: Vec<f64> = y.iter().map(|v| v / final_value).collect();
    let peak = normalized.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let trough = normalized.iter().copied().fold(0.0, f64::min);
    let first_reaching = |level: f64| normalized.iter().position(|&v| v >= level).map(|i| t[i]);
    let rise_time = match (first_reaching(0.1), first_reaching(0.9)) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let settling_time = match normalized.iter().rposition(|v| (v - 1.0).abs() > 0.02) {
        None => Some(0.0),
        Some(i) if i + 1 < t.len() => Some(t[i + 1]),
        Some(_) => None, // still outside the band at the end of the window
    };
    Some(StepInfo {
        final_value,
        overshoot_pct: 100.0 * (peak - 1.0).max(0.0),
        undershoot_pct: (-100.0 * trough).max(0.0),
        rise_time,
        settling_time,
    })
}

/// Root locus of `den(s) + κ num(s) = 0` for `κ = c·K` with `c` from 0 to large,
/// as polylines that follow each closed-loop pole.
fn root_locus(den: &[f64], num: &[f64], plant_gain: f64) -> skeg_lab::Result<Vec<Vec<[f64; 2]>>> {
    // Scale the sweep to the plant: κ₀ = ρ^(n−m), with ρ the largest root magnitude.
    let rho = roots_of(den)?
        .iter()
        .chain(&roots_of(num)?)
        .map(|r| r.norm())
        .fold(1.0, f64::max);
    let excess = i32::try_from(den.len().saturating_sub(num.len())).unwrap_or(0);
    let kappa0 = rho.powi(excess.max(1));
    let sign = if plant_gain < 0.0 { -1.0 } else { 1.0 };
    let mut gains = vec![0.0];
    gains.extend(
        logspace(-4.0, 4.0, LOCUS_SAMPLES)
            .iter()
            .map(|c| sign * c * kappa0),
    );

    let mut finished: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut branches: Vec<Vec<[f64; 2]>> = Vec::new();
    for kappa in gains {
        let scaled: Vec<f64> = num.iter().map(|c| kappa * c).collect();
        let roots = roots_of(&poly_add(den, &scaled))?;
        if roots.len() != branches.len() {
            // Degree changed (κ = −1 with as many zeros as poles): start over.
            finished.append(&mut branches);
            branches = roots.iter().map(|r| vec![[r.re, r.im]]).collect();
            continue;
        }
        let mut free: Vec<C64> = roots;
        for branch in &mut branches {
            let [x, y] = *branch.last().unwrap_or(&[0.0, 0.0]);
            let last = C64::new(x, y);
            let (i, _) = free
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - last).norm().total_cmp(&(b.1 - last).norm()))
                .unwrap_or((0, &last));
            let r = free.swap_remove(i);
            branch.push([r.re, r.im]);
        }
    }
    finished.append(&mut branches);
    Ok(finished)
}

/// Bode data and margins of `k G` on a grid spanning the plant's corner frequencies.
fn loop_frequency_response(
    g: &TransferFunction,
    k: f64,
    poles: &[C64],
    zeros: &[C64],
) -> (BodeData, Margins) {
    let magnitudes: Vec<f64> = poles
        .iter()
        .chain(zeros)
        .map(|r| r.norm())
        .filter(|&m| m > 1e-9)
        .collect();
    let lo = magnitudes.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = magnitudes.iter().copied().fold(0.0, f64::max);
    let (lo, hi) = if magnitudes.is_empty() {
        (-2.0, 2.0)
    } else {
        ((lo.log10() - 2.0).floor(), (hi.log10() + 2.0).ceil())
    };
    let omega = logspace(lo.max(-4.0), hi.min(6.0), BODE_SAMPLES);
    let l = |s: C64| g.eval(s) * k;
    let bode = skeg_lab::control::bode(&l, &omega);
    let data = BodeData {
        log_omega: omega.iter().map(|w| w.log10()).collect(),
        mag_db: bode.mag_db,
        phase_deg: bode.phase_deg,
    };
    (data, margins(&l, &omega))
}

/// Polynomial roots via the companion matrix (no roots for a constant).
fn roots_of(p: &[f64]) -> skeg_lab::Result<Vec<C64>> {
    let p = trim(p);
    if p.len() <= 1 {
        return Ok(Vec::new());
    }
    TransferFunction::new(&[1.0], &p)?.poles()
}

fn sorted(mut v: Vec<C64>) -> Vec<C64> {
    v.sort_by(|a, b| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im)));
    v
}

/// Drop leading (near-)zero coefficients.
fn trim(p: &[f64]) -> Vec<f64> {
    let scale = p.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
    let first = p
        .iter()
        .position(|c| c.abs() > 1e-14 * scale)
        .unwrap_or_else(|| p.len().saturating_sub(1));
    p[first..].to_vec()
}

/// Product of two polynomials (highest power first).
pub fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// Sum of two polynomials (highest power first), aligned at the constant term.
fn poly_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    let pad = |p: &[f64]| {
        let mut v = vec![0.0; n - p.len()];
        v.extend_from_slice(p);
        v
    };
    pad(a).iter().zip(pad(b)).map(|(x, y)| x + y).collect()
}

/// `p(0)`: the constant coefficient.
fn poly_eval_zero(p: &[f64]) -> f64 {
    p.last().copied().unwrap_or(0.0)
}

/// A starting point: a plant, a feedback gain and what to try.
#[derive(Clone, Debug)]
pub struct Preset {
    /// Menu name.
    pub name: &'static str,
    /// What the preset shows and what to try.
    pub note: &'static str,
    /// The plant.
    pub plant: Plant,
    /// Feedback gain.
    pub k: f64,
}

/// The built-in presets.
pub fn presets() -> Vec<Preset> {
    let p = Plant::new;
    vec![
        Preset {
            name: "Second order: damping and speed",
            note: "Drag the pole pair. Its angle from the negative real axis sets the \
                   damping (overshoot); its distance from the origin sets the speed. \
                   Drag it onto the imaginary axis and the ringing never dies out.",
            plant: p(vec![Root::pole_pair(-0.6, 2.0)]),
            k: 1.0,
        },
        Preset {
            name: "Dominant poles",
            note: "A fast real pole at −10 barely changes the response: the slow pair \
                   dominates. Drag the real pole toward the pair and watch it start to \
                   matter.",
            plant: p(vec![Root::pole_pair(-1.0, 1.5), Root::pole(-10.0)]),
            k: 1.0,
        },
        Preset {
            name: "A zero adds overshoot",
            note: "A left-half-plane zero near the poles speeds up the rise and adds \
                   overshoot, even with well-damped poles. Slide it left until it stops \
                   mattering.",
            plant: p(vec![Root::pole(-1.0), Root::pole(-3.0), Root::zero(-0.6)]),
            k: 1.0,
        },
        Preset {
            name: "Right-half-plane zero",
            note: "G = 2(1 − s)/((s + 1)(s + 2)): the zero at +1 makes the step start off \
                   in the wrong direction. Raise k: the closed loop gets faster but the \
                   dip gets deeper, and a closed-loop pole heads for the zero in the \
                   right half-plane (unstable past k = 1).",
            plant: p(vec![Root::pole(-1.0), Root::pole(-2.0), Root::zero(1.0)]).negated(),
            k: 0.5,
        },
        Preset {
            name: "Stabilize an unstable pole",
            note: "G = 2(s + 2)/((s − 1)(s + 4)): the pole at +1 makes the plant unstable \
                   on its own. Raise k past 1 and the closed-loop poles (orange) cross \
                   into the left half-plane.",
            plant: p(vec![Root::pole(1.0), Root::pole(-4.0), Root::zero(-2.0)]),
            k: 0.5,
        },
        Preset {
            name: "Lightly damped resonance",
            note: "A pair close to the imaginary axis rings for a long time and gives a \
                   tall resonant peak in the Bode magnitude. Feedback makes it worse: \
                   watch the phase margin.",
            plant: p(vec![Root::pole_pair(-0.08, 3.0), Root::pole(-1.0)]),
            k: 1.0,
        },
        Preset {
            name: "Near cancellation",
            note: "A zero almost on top of a pole nearly cancels it, but not quite: the \
                   step shows a slow, small tail. Pull them apart and compare.",
            plant: p(vec![
                Root::pole(-0.3),
                Root::zero(-0.33),
                Root::pole_pair(-2.0, 2.0),
            ]),
            k: 1.0,
        },
        Preset {
            name: "Type-1 plant and a lead zero",
            note: "1/(s(s+1)(s+5)) under feedback: the integrator removes steady-state \
                   error, but high gain destabilizes it. Add a zero near −1.5 (a lead \
                   compensator) and see how much more gain it tolerates.",
            plant: Plant {
                gain: 5.0,
                ..p(vec![Root::pole(0.0), Root::pole(-1.0), Root::pole(-5.0)])
            },
            k: 1.0,
        },
    ]
}

/// A goal to reach by editing the plant or the gain.
#[derive(Clone, Copy, Debug)]
pub struct Challenge {
    /// Short name.
    pub name: &'static str,
    /// The goal, in words.
    pub goal: &'static str,
    /// Index into [`presets`] to start from.
    pub preset: usize,
    /// Whether the goal is met.
    pub check: fn(&Analysis) -> bool,
}

/// The built-in challenges.
pub fn challenges() -> Vec<Challenge> {
    vec![
        Challenge {
            name: "Fast and smooth",
            goal: "Plant step (blue): overshoot under 5 % and 2 % settling under 2 s.",
            preset: 0,
            check: |a| {
                a.open_step.info.is_some_and(|i| {
                    i.overshoot_pct < 5.0 && i.settling_time.is_some_and(|t| t < 2.0)
                })
            },
        },
        Challenge {
            name: "Tame the unstable pole",
            goal: "Closed loop (orange): stable, settling under 3 s, overshoot under 20 %. \
                   Change only k, or move the zero too.",
            preset: 4,
            check: |a| {
                a.closed_step.info.is_some_and(|i| {
                    i.overshoot_pct < 20.0 && i.settling_time.is_some_and(|t| t < 3.0)
                })
            },
        },
        Challenge {
            name: "Wrong way first",
            goal: "Make the plant step (blue) dip below −50 % before it rises to 1. \
                   Keep it stable.",
            preset: 3,
            check: |a| a.open_step.info.is_some_and(|i| i.undershoot_pct > 50.0),
        },
        Challenge {
            name: "Lead compensation",
            goal: "With k ≥ 5 on the type-1 plant, get a stable closed loop with a phase \
                   margin above 40°. Add a zero (and a fast pole to keep it proper).",
            preset: 7,
            check: |a| {
                a.k >= 5.0
                    && a.closed_loop_stable()
                    && a.margins.phase_margin().is_some_and(|pm| pm.value > 40.0)
            },
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + b.abs())
    }

    #[test]
    fn pair_factor_and_dc_normalization() {
        let plant = Plant::new(vec![Root::pole_pair(-1.0, 2.0), Root::zero(-4.0)]);
        assert_eq!(plant.monic(Kind::Pole), vec![1.0, 2.0, 5.0]);
        assert_eq!(plant.monic(Kind::Zero), vec![1.0, 4.0]);
        assert!(close(plant.effective_gain(), 5.0 / 4.0, 1e-15));
        let g = plant.transfer_function().unwrap();
        assert!(close(g.eval(C64::new(0.0, 0.0)).re, 1.0, 1e-14));
    }

    #[test]
    fn integrator_is_not_normalized() {
        let plant = Plant {
            gain: 3.0,
            ..Plant::new(vec![Root::pole(0.0), Root::pole(-1.0)])
        };
        assert!(!plant.dc_normalizable());
        assert!(close(plant.effective_gain(), 3.0, 0.0));
    }

    #[test]
    fn rhp_zero_with_negative_gain_undershoots() {
        let plant = Plant::new(vec![Root::pole(-1.0), Root::pole(-2.0), Root::zero(1.0)]).negated();
        assert!(close(plant.effective_gain(), -2.0, 1e-15));
        let a = Analysis::new(&plant, 0.5).unwrap();
        let info = a.open_step.info.unwrap();
        assert!(close(info.final_value, 1.0, 1e-12));
        assert!(info.undershoot_pct > 5.0, "{info:?}");
    }

    #[test]
    fn second_order_overshoot_matches_formula() {
        // ζ = 0.5: overshoot exp(−πζ/√(1−ζ²)) ≈ 16.3 %.
        let (zeta, wn) = (0.5_f64, 2.0_f64);
        let pole = Root::pole_pair(-zeta * wn, wn * (1.0 - zeta * zeta).sqrt());
        let a = Analysis::new(&Plant::new(vec![pole]), 1.0).unwrap();
        let info = a.open_step.info.unwrap();
        let want = 100.0 * (-std::f64::consts::PI * zeta / (1.0 - zeta * zeta).sqrt()).exp();
        assert!(
            (info.overshoot_pct - want).abs() < 0.05,
            "{} vs {want}",
            info.overshoot_pct
        );
        // 2 % settling ≈ 4/(ζ ωn) = 4 s for this damping (within the envelope bound).
        let ts = info.settling_time.unwrap();
        assert!(ts > 2.5 && ts < 4.2, "{ts}");
    }

    #[test]
    fn closed_loop_poles_solve_characteristic_equation() {
        let plant = Plant::new(vec![Root::pole(1.0), Root::pole(-4.0), Root::zero(-2.0)]);
        let k = 3.0;
        let a = Analysis::new(&plant, k).unwrap();
        // den + k K num = s² + 3s − 4 + 3·2·(s + 2)·... with K = (−4)/2 = −2.
        let kk = k * plant.effective_gain();
        for p in &a.closed_poles {
            let den = p * p + 3.0 * p - 4.0;
            let num = p + 2.0;
            assert!((den + kk * num).norm() < 1e-9);
        }
    }

    #[test]
    fn locus_starts_at_poles_and_ends_near_zeros() {
        let plant = Plant::new(vec![Root::pole(-1.0), Root::pole(-3.0), Root::zero(-2.0)]);
        let a = Analysis::new(&plant, 1.0).unwrap();
        assert_eq!(a.locus.len(), 2);
        let starts: Vec<f64> = a.locus.iter().map(|b| b[0][0]).collect();
        assert!(starts.iter().any(|&x| close(x, -1.0, 1e-9)));
        assert!(starts.iter().any(|&x| close(x, -3.0, 1e-9)));
        // One branch ends at the zero; the other runs off to −∞.
        let ends: Vec<f64> = a.locus.iter().map(|b| b.last().unwrap()[0]).collect();
        assert!(ends.iter().any(|&x| (x + 2.0).abs() < 1e-2), "{ends:?}");
        assert!(ends.iter().any(|&x| x < -100.0), "{ends:?}");
    }

    #[test]
    fn improper_change_is_refused() {
        let plant = Plant::new(vec![Root::pole(-1.0)]);
        let mut roots = plant.roots.clone();
        roots.push(Root::zero_pair(-1.0, 1.0));
        assert!(plant.check_change(roots).is_some());
        assert!(plant.check_change(Vec::new()).is_some());
    }

    #[test]
    fn presets_analyse_and_challenges_start_unsolved() {
        let presets = presets();
        for p in &presets {
            Analysis::new(&p.plant, p.k).unwrap_or_else(|e| panic!("{}: {e}", p.name));
        }
        for c in challenges() {
            let p = &presets[c.preset];
            let a = Analysis::new(&p.plant, p.k).unwrap();
            assert!(
                !(c.check)(&a),
                "challenge '{}' is solved at the start",
                c.name
            );
        }
    }

    #[test]
    fn unstable_pole_preset_is_stabilized_by_gain() {
        // den + k K num = s² + (3 + 2k) s + 4k − 4: stable exactly for k > 1.
        let p = &presets()[4];
        assert!(!Analysis::new(&p.plant, 0.9).unwrap().closed_loop_stable());
        assert!(Analysis::new(&p.plant, 1.1).unwrap().closed_loop_stable());
    }

    #[test]
    fn every_challenge_has_a_solution() {
        let presets = presets();
        let challenges = challenges();
        let solve = |i: usize, edit: &dyn Fn(&mut Plant), k: f64| {
            let c = challenges[i];
            let mut plant = presets[c.preset].plant.clone();
            edit(&mut plant);
            let a = Analysis::new(&plant, k).unwrap();
            assert!((c.check)(&a), "no solution found for {}", c.name);
        };
        // Fast and smooth: a well-damped, fast pair.
        solve(0, &|p| p.roots[0] = Root::pole_pair(-3.0, 1.0), 1.0);
        // Tame the unstable pole: high gain pulls the slow pole toward the zero at −2.
        solve(1, &|_| {}, 10.0);
        // Wrong way first: a right-half-plane zero close to the origin.
        solve(2, &|p| p.roots[2] = Root::zero(0.3), 0.5);
        // Lead compensation: a zero at −1.5 and a fast pole at −15.
        solve(
            3,
            &|p| {
                p.roots.push(Root::zero(-1.5));
                p.roots.push(Root::pole(-15.0));
            },
            5.0,
        );
    }
}
