//! Single-input single-output transfer functions (Brunton & Kutz, Sec. 8.8).

use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

use skeg_lab_core::linalg::eigenvalues;
use skeg_lab_core::{C64, Error, Mat, Result};

use crate::StateSpace;
use crate::poly;

/// Relative size below which coefficients produced by [`TransferFunction::from_ss`]
/// are treated as cancellation round-off.
const SS2TF_CHOP: f64 = 1e-12;

/// Rational transfer function `G(s) = num(s) / den(s)` with real coefficients,
/// stored highest power first like MATLAB's `tf(num, den)`.
///
/// The denominator is kept monic. Arithmetic does not cancel common factors
/// (MATLAB's `minreal` would), so `G / G` has repeated poles and zeros but still
/// evaluates to one.
///
/// Build one from coefficients, or with the Laplace variable and ordinary
/// arithmetic:
///
/// ```
/// use skeg_lab_control::TransferFunction;
///
/// let s = TransferFunction::s();
/// let g = 1.0 / (&s * &s + &s + 2.0);
/// assert_eq!(g, TransferFunction::new(&[1.0], &[1.0, 1.0, 2.0])?);
/// # Ok::<(), skeg_lab_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct TransferFunction {
    num: Vec<f64>,
    den: Vec<f64>,
}

impl TransferFunction {
    /// `num(s) / den(s)` from coefficient vectors, highest power first.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if either vector is empty, the denominator is
    /// identically zero, or a coefficient is not finite.
    pub fn new(num: &[f64], den: &[f64]) -> Result<Self> {
        if num.is_empty() || den.is_empty() {
            return Err(Error::InvalidArgument("empty coefficient vector".into()));
        }
        if num.iter().chain(den).any(|c| !c.is_finite()) {
            return Err(Error::InvalidArgument("non-finite coefficient".into()));
        }
        if den.iter().all(|&c| c == 0.0) {
            return Err(Error::InvalidArgument("zero denominator".into()));
        }
        Ok(Self::normalized(num, den))
    }

    /// Trim leading zeros and make the denominator monic. Callers guarantee a
    /// nonzero denominator.
    fn normalized(num: &[f64], den: &[f64]) -> Self {
        let den = poly::trim(den.to_vec());
        let lead = den[0];
        Self {
            num: poly::scale(num, 1.0 / lead),
            den: poly::scale(&den, 1.0 / lead),
        }
    }

    /// The Laplace variable `s`, for building transfer functions arithmetically.
    pub fn s() -> Self {
        Self {
            num: vec![1.0, 0.0],
            den: vec![1.0],
        }
    }

    /// The constant gain `k`.
    pub fn gain(k: f64) -> Self {
        Self {
            num: vec![k],
            den: vec![1.0],
        }
    }

    /// Numerator coefficients, highest power first.
    pub fn num(&self) -> &[f64] {
        &self.num
    }

    /// Denominator coefficients, highest power first (monic).
    pub fn den(&self) -> &[f64] {
        &self.den
    }

    /// Evaluate `G(s)` at a complex point.
    pub fn eval(&self, s: C64) -> C64 {
        poly::eval(&self.num, s) / poly::eval(&self.den, s)
    }

    /// Frequency response `G(iω)`.
    pub fn freq(&self, omega: f64) -> C64 {
        self.eval(C64::new(0.0, omega))
    }

    /// Roots of the denominator, sorted by real part.
    pub fn poles(&self) -> Result<Vec<C64>> {
        poly::roots(&self.den)
    }

    /// Roots of the numerator, sorted by real part.
    pub fn zeros(&self) -> Result<Vec<C64>> {
        poly::roots(&self.num)
    }

    /// All poles in the open left half-plane.
    pub fn is_stable(&self) -> Result<bool> {
        Ok(self.poles()?.iter().all(|p| p.re < 0.0))
    }

    /// Proper: `deg num ≤ deg den`, so `G(iω)` stays bounded as `ω → ∞`.
    pub fn is_proper(&self) -> bool {
        poly::degree(&self.num) <= poly::degree(&self.den)
    }

    /// Negative-feedback interconnection `G / (1 + G H)`, like MATLAB's
    /// `feedback(G, H)`. Use [`TransferFunction::gain`]`(1.0)` for unity feedback.
    #[must_use]
    pub fn feedback(&self, h: &Self) -> Self {
        let num = poly::mul(&self.num, &h.den);
        let den = poly::add(&poly::mul(&self.den, &h.den), &poly::mul(&self.num, &h.num));
        Self::normalized(&num, &den)
    }

    /// Transfer function `C (sI − A)⁻¹ B + D` of a single-input single-output
    /// model, like MATLAB's `ss2tf`.
    ///
    /// Uses the matrix determinant lemma: with `a(s) = det(sI − A)`,
    /// `C adj(sI − A) B = det(sI − A + BC) − a(s)`, so
    /// `num = charpoly(A − BC) − charpoly(A) + D·charpoly(A)`. Each
    /// characteristic polynomial comes from the eigenvalues, which is accurate for
    /// the small, well-scaled models in this crate.
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] if the model is not SISO, and
    /// [`Error::Eigen`](skeg_lab_core::Error) if an eigenvalue computation fails.
    pub fn from_ss(sys: &StateSpace) -> Result<Self> {
        if sys.n_inputs() != 1 || sys.n_outputs() != 1 {
            return Err(Error::Dimension(format!(
                "from_ss: need a SISO model, got {} inputs and {} outputs",
                sys.n_inputs(),
                sys.n_outputs()
            )));
        }
        let a_poly = charpoly(&sys.a)?;
        let abc = &sys.a - &sys.b * &sys.c;
        let num = poly::add(
            &poly::add(&charpoly(&abc)?, &poly::scale(&a_poly, -1.0)),
            &poly::scale(&a_poly, sys.d[(0, 0)]),
        );
        Ok(Self::normalized(&poly::chop(&num, SS2TF_CHOP), &a_poly))
    }

    /// State-space realization in controllable canonical form, matching MATLAB's
    /// `tf2ss`: for `(b₀sⁿ + … + bₙ) / (sⁿ + a₁sⁿ⁻¹ + … + aₙ)`,
    ///
    /// ```text
    /// A = [-a₁ -a₂ … -aₙ]    B = [1]    C = [b₁−a₁b₀ … bₙ−aₙb₀]    D = b₀
    ///     [ 1   0  …  0 ]        [0]
    ///     [ ⋱           ]        [⋮]
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if the transfer function is improper.
    pub fn to_ss(&self) -> Result<StateSpace> {
        if !self.is_proper() {
            return Err(Error::InvalidArgument(
                "to_ss: improper transfer function has no state-space realization".into(),
            ));
        }
        let n = poly::degree(&self.den);
        let a = &self.den;
        let mut b = vec![0.0; n + 1 - self.num.len()];
        b.extend_from_slice(&self.num);
        let am = Mat::from_fn(n, n, |i, j| match i {
            0 => -a[j + 1],
            _ if i == j + 1 => 1.0,
            _ => 0.0,
        });
        let bm = Mat::from_fn(n, 1, |i, _| if i == 0 { 1.0 } else { 0.0 });
        let cm = Mat::from_fn(1, n, |_, j| b[j + 1] - a[j + 1] * b[0]);
        let dm = Mat::from_fn(1, 1, |_, _| b[0]);
        StateSpace::new(am, bm, cm, dm)
    }
}

/// Characteristic polynomial `det(sI − A)`, built from the eigenvalues.
fn charpoly(a: &Mat) -> Result<Vec<f64>> {
    Ok(poly::from_roots(&eigenvalues(a.as_ref())?))
}

impl From<f64> for TransferFunction {
    fn from(k: f64) -> Self {
        Self::gain(k)
    }
}

impl TryFrom<&StateSpace> for TransferFunction {
    type Error = Error;

    fn try_from(sys: &StateSpace) -> Result<Self> {
        Self::from_ss(sys)
    }
}

impl fmt::Display for TransferFunction {
    /// MATLAB-style fraction:
    ///
    /// ```text
    ///       1
    /// -----------
    /// s^2 + s + 2
    /// ```
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let num = poly::format(&self.num, "s");
        if self.den.len() == 1 {
            return f.write_str(&num);
        }
        let den = poly::format(&self.den, "s");
        let width = num.chars().count().max(den.chars().count());
        let center = |t: &str| {
            let pad = (width - t.chars().count()) / 2;
            format!("{}{t}", " ".repeat(pad))
        };
        writeln!(f, "{}", center(&num))?;
        writeln!(f, "{}", "-".repeat(width))?;
        write!(f, "{}", center(&den))
    }
}

impl Neg for &TransferFunction {
    type Output = TransferFunction;

    fn neg(self) -> TransferFunction {
        TransferFunction {
            num: poly::scale(&self.num, -1.0),
            den: self.den.clone(),
        }
    }
}

impl Neg for TransferFunction {
    type Output = Self;

    fn neg(self) -> Self {
        -&self
    }
}

impl Add for &TransferFunction {
    type Output = TransferFunction;

    fn add(self, rhs: Self) -> TransferFunction {
        let num = poly::add(
            &poly::mul(&self.num, &rhs.den),
            &poly::mul(&rhs.num, &self.den),
        );
        TransferFunction::normalized(&num, &poly::mul(&self.den, &rhs.den))
    }
}

impl Sub for &TransferFunction {
    type Output = TransferFunction;

    fn sub(self, rhs: Self) -> TransferFunction {
        self + &-rhs
    }
}

impl Mul for &TransferFunction {
    type Output = TransferFunction;

    fn mul(self, rhs: Self) -> TransferFunction {
        TransferFunction::normalized(
            &poly::mul(&self.num, &rhs.num),
            &poly::mul(&self.den, &rhs.den),
        )
    }
}

impl Div for &TransferFunction {
    type Output = TransferFunction;

    /// # Panics
    ///
    /// If `rhs` is identically zero.
    fn div(self, rhs: Self) -> TransferFunction {
        assert!(
            rhs.num.iter().any(|&c| c != 0.0),
            "division by the zero transfer function"
        );
        TransferFunction::normalized(
            &poly::mul(&self.num, &rhs.den),
            &poly::mul(&self.den, &rhs.num),
        )
    }
}

/// Forward the owned and `f64` operand combinations of a binary operator to the
/// `&TransferFunction op &TransferFunction` implementation, the way `std` does
/// for its numeric types.
macro_rules! forward_binop {
    ($($trait:ident :: $method:ident),*) => {$(
        impl $trait for TransferFunction {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                (&self).$method(&rhs)
            }
        }
        impl $trait<&TransferFunction> for TransferFunction {
            type Output = Self;
            fn $method(self, rhs: &Self) -> Self {
                (&self).$method(rhs)
            }
        }
        impl $trait<TransferFunction> for &TransferFunction {
            type Output = TransferFunction;
            fn $method(self, rhs: TransferFunction) -> TransferFunction {
                self.$method(&rhs)
            }
        }
        impl $trait<f64> for TransferFunction {
            type Output = Self;
            fn $method(self, rhs: f64) -> Self {
                (&self).$method(&Self::gain(rhs))
            }
        }
        impl $trait<f64> for &TransferFunction {
            type Output = TransferFunction;
            fn $method(self, rhs: f64) -> TransferFunction {
                self.$method(&TransferFunction::gain(rhs))
            }
        }
        impl $trait<TransferFunction> for f64 {
            type Output = TransferFunction;
            fn $method(self, rhs: TransferFunction) -> TransferFunction {
                (&TransferFunction::gain(self)).$method(&rhs)
            }
        }
        impl $trait<&TransferFunction> for f64 {
            type Output = TransferFunction;
            fn $method(self, rhs: &TransferFunction) -> TransferFunction {
                (&TransferFunction::gain(self)).$method(rhs)
            }
        }
    )*};
}

forward_binop!(Add::add, Sub::sub, Mul::mul, Div::div);

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn spring_mass() -> StateSpace {
        // Book Sec. 8.8 / CH08_SEC08_1: ẍ + ẋ + 2x = u, y = x.
        StateSpace::new(
            Mat::from_fn(2, 2, |i, j| [[0.0, 1.0], [-2.0, -1.0]][i][j]),
            Mat::from_fn(2, 1, |i, _| [0.0, 1.0][i]),
            Mat::from_fn(1, 2, |_, j| [1.0, 0.0][j]),
            Mat::zeros(1, 1),
        )
        .unwrap()
    }

    fn assert_coeffs(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert_relative_eq!(*g, *w, epsilon = 1e-12);
        }
    }

    #[test]
    fn arithmetic_builds_the_book_example() {
        let s = TransferFunction::s();
        let g = 1.0 / (&s * &s + &s + 2.0);
        assert_eq!(g.num(), &[1.0]);
        assert_eq!(g.den(), &[1.0, 1.0, 2.0]);
        assert_eq!(g.to_string(), "     1\n-----------\ns^2 + s + 2");
    }

    #[test]
    fn denominator_is_normalized() {
        let g = TransferFunction::new(&[0.0, 4.0], &[2.0, 2.0]).unwrap();
        assert_eq!(g.num(), &[2.0]);
        assert_eq!(g.den(), &[1.0, 1.0]);
        assert!(TransferFunction::new(&[1.0], &[0.0, 0.0]).is_err());
    }

    #[test]
    fn ss2tf_spring_mass() {
        let g = TransferFunction::from_ss(&spring_mass()).unwrap();
        assert_coeffs(g.num(), &[1.0]);
        assert_coeffs(g.den(), &[1.0, 1.0, 2.0]);
    }

    #[test]
    fn tf2ss_is_controllable_canonical_form() {
        // Book p. 313 prints A = [-1 -2; 1 0], B = [1; 0], C = [0 1], D = 0.
        let g = TransferFunction::new(&[1.0], &[1.0, 1.0, 2.0]).unwrap();
        let sys = g.to_ss().unwrap();
        assert_coeffs(
            &[sys.a[(0, 0)], sys.a[(0, 1)], sys.a[(1, 0)], sys.a[(1, 1)]],
            &[-1.0, -2.0, 1.0, 0.0],
        );
        assert_coeffs(&[sys.b[(0, 0)], sys.b[(1, 0)]], &[1.0, 0.0]);
        assert_coeffs(&[sys.c[(0, 0)], sys.c[(0, 1)]], &[0.0, 1.0]);
        assert_coeffs(&[sys.d[(0, 0)]], &[0.0]);
    }

    #[test]
    fn ss_round_trip_with_feedthrough() {
        let g = TransferFunction::new(&[2.0, 3.0, -1.0], &[1.0, 4.0, 5.0]).unwrap();
        let back = TransferFunction::from_ss(&g.to_ss().unwrap()).unwrap();
        assert_coeffs(back.num(), g.num());
        assert_coeffs(back.den(), g.den());
    }

    #[test]
    fn feedback_of_integrator() {
        // L = 1/s: T = L/(1+L) = 1/(s+1), S = 1/(1+L) = s/(s+1).
        let l = TransferFunction::new(&[1.0], &[1.0, 0.0]).unwrap();
        let t = l.feedback(&TransferFunction::gain(1.0));
        assert_coeffs(t.num(), &[1.0]);
        assert_coeffs(t.den(), &[1.0, 1.0]);
        let s = TransferFunction::gain(1.0).feedback(&l);
        assert_coeffs(s.num(), &[1.0, 0.0]);
        assert_coeffs(s.den(), &[1.0, 1.0]);
    }

    #[test]
    fn poles_zeros_and_stability() {
        let g = TransferFunction::new(&[1.0, 1.0], &[1.0, -2.0]).unwrap();
        assert_relative_eq!(g.poles().unwrap()[0].re, 2.0, epsilon = 1e-12);
        assert_relative_eq!(g.zeros().unwrap()[0].re, -1.0, epsilon = 1e-12);
        assert!(!g.is_stable().unwrap());
        assert!(g.is_proper());
        assert!(!TransferFunction::s().is_proper());
    }

    #[test]
    fn eval_matches_state_space() {
        let sys = spring_mass();
        let g = TransferFunction::from_ss(&sys).unwrap();
        let s = C64::new(0.3, 1.7);
        let a = g.eval(s);
        let b = sys.eval(s)[(0, 0)];
        assert_relative_eq!(a.re, b.re, epsilon = 1e-12);
        assert_relative_eq!(a.im, b.im, epsilon = 1e-12);
    }
}
