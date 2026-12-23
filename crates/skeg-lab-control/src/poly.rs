//! Real polynomials stored as coefficient slices, highest power first
//! (the MATLAB / `numpy.polyval` order): `[1, 1, 2]` is `s² + s + 2`.

use skeg_lab_core::linalg::eigenvalues;
use skeg_lab_core::{C64, Mat, Result};

/// Drop leading zero coefficients, keeping at least one entry.
pub(crate) fn trim(mut p: Vec<f64>) -> Vec<f64> {
    let first = p.iter().position(|&c| c != 0.0).unwrap_or(p.len() - 1);
    p.drain(..first);
    p
}

/// Set coefficients below `rel_tol · max|p|` to exactly zero, then [`trim`].
/// Cleans up the round-off left behind when two polynomials nearly cancel.
pub(crate) fn chop(p: &[f64], rel_tol: f64) -> Vec<f64> {
    let scale = p.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
    trim(
        p.iter()
            .map(|&c| if c.abs() <= rel_tol * scale { 0.0 } else { c })
            .collect(),
    )
}

/// `a + b`, aligned on the constant term.
pub(crate) fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len().max(b.len());
    let pad = |p: &[f64], k: usize| k.checked_sub(n - p.len()).map_or(0.0, |i| p[i]);
    trim((0..n).map(|k| pad(a, k) + pad(b, k)).collect())
}

/// `c · p`.
pub(crate) fn scale(p: &[f64], c: f64) -> Vec<f64> {
    trim(p.iter().map(|x| x * c).collect())
}

/// `a · b` (coefficient convolution).
pub(crate) fn mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (o, y) in out[i..].iter_mut().zip(b) {
            *o += x * y;
        }
    }
    trim(out)
}

/// `p(s)` by Horner's rule.
pub(crate) fn eval(p: &[f64], s: C64) -> C64 {
    p.iter()
        .fold(C64::new(0.0, 0.0), |acc, &c| acc * s + C64::new(c, 0.0))
}

/// Polynomial degree (a nonzero constant and the zero polynomial both have degree 0).
pub(crate) fn degree(p: &[f64]) -> usize {
    p.len() - 1
}

/// Roots, as eigenvalues of the companion matrix (what `numpy.roots` does).
pub(crate) fn roots(p: &[f64]) -> Result<Vec<C64>> {
    let p = trim(p.to_vec());
    let n = degree(&p);
    if n == 0 {
        return Ok(Vec::new());
    }
    let companion = Mat::from_fn(n, n, |i, j| match i {
        0 => -p[j + 1] / p[0],
        _ if i == j + 1 => 1.0,
        _ => 0.0,
    });
    eigenvalues(companion.as_ref())
}

/// Monic polynomial `∏ (s − rᵢ)`; the roots must come in conjugate pairs so the
/// result is real (imaginary round-off is discarded).
pub(crate) fn from_roots(r: &[C64]) -> Vec<f64> {
    let mut c = vec![C64::new(1.0, 0.0)];
    for &root in r {
        let mut next = vec![C64::new(0.0, 0.0); c.len() + 1];
        for (k, &ck) in c.iter().enumerate() {
            next[k] += ck;
            next[k + 1] -= ck * root;
        }
        c = next;
    }
    c.iter().map(|z| z.re).collect()
}

/// Human-readable form in the variable `var`, e.g. `s^2 + 0.5 s - 2`.
pub(crate) fn format(p: &[f64], var: &str) -> String {
    let n = degree(p);
    let mut out = String::new();
    for (k, &c) in p.iter().enumerate() {
        if c == 0.0 && n != 0 {
            continue;
        }
        let power = n - k;
        let mag = c.abs();
        if out.is_empty() {
            if c < 0.0 {
                out.push('-');
            }
        } else {
            out.push_str(if c < 0.0 { " - " } else { " + " });
        }
        #[expect(clippy::float_cmp, reason = "a unit coefficient is printed implicitly")]
        let unit = mag == 1.0;
        if !unit || power == 0 {
            out.push_str(&number(mag));
            if power > 0 {
                out.push(' ');
            }
        }
        match power {
            0 => {}
            1 => out.push_str(var),
            _ => {
                out.push_str(var);
                out.push('^');
                out.push_str(&power.to_string());
            }
        }
    }
    if out.is_empty() { "0".into() } else { out }
}

/// Integers without a decimal point, others to 4 significant digits.
fn number(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{x:.0}")
    } else {
        let s = format!("{x:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn arithmetic() {
        assert_eq!(mul(&[1.0, 1.0], &[1.0, -1.0]), vec![1.0, 0.0, -1.0]);
        assert_eq!(add(&[1.0, 1.0, 2.0], &[3.0]), vec![1.0, 1.0, 5.0]);
        assert_eq!(add(&[1.0, 1.0], &[-1.0, 0.0]), vec![1.0]);
        assert_eq!(scale(&[1.0, 2.0], 0.0), vec![0.0]);
    }

    #[test]
    fn horner_matches_direct_evaluation() {
        let s = C64::new(0.5, 2.0);
        let got = eval(&[1.0, 1.0, 2.0], s);
        let want = s * s + s + C64::new(2.0, 0.0);
        assert_relative_eq!(got.re, want.re);
        assert_relative_eq!(got.im, want.im);
    }

    #[test]
    fn roots_round_trip() {
        let p = [2.0, -6.0, 4.0]; // 2(s-1)(s-2)
        let r = roots(&p).unwrap();
        assert_relative_eq!(r[0].re, 1.0, epsilon = 1e-12);
        assert_relative_eq!(r[1].re, 2.0, epsilon = 1e-12);
        assert_eq!(from_roots(&r).len(), 3);
        for (got, want) in from_roots(&r).iter().zip([1.0, -3.0, 2.0]) {
            assert_relative_eq!(*got, want, epsilon = 1e-12);
        }
    }

    #[test]
    fn pretty_print() {
        assert_eq!(format(&[1.0, 1.0, 2.0], "s"), "s^2 + s + 2");
        assert_eq!(format(&[-1.0, 0.0, 0.5], "s"), "-s^2 + 0.5");
        assert_eq!(format(&[2.5, -1.0], "s"), "2.5 s - 1");
        assert_eq!(format(&[0.0], "s"), "0");
    }
}
