//! Wavelets (Sections 2.5–2.6): the Haar and Mexican hat wavelets, and a multilevel
//! 2-D Haar transform for image compression.
//!
//! The 2-D transform reproduces `PyWavelets` with `wavelet='db1'` (Haar) and its
//! default `mode='symmetric'`: an odd-length signal is extended by repeating its last
//! sample, so a level of an `n`-point signal has `⌈n/2⌉` coefficients.

use std::f64::consts::FRAC_1_SQRT_2;

use skeg_lab_core::{Mat, MatRef};

use crate::filter::keep_threshold;

/// The Haar mother wavelet: `1` on `[0, ½)`, `−1` on `[½, 1)`, `0` elsewhere (Eq. 2.69).
pub fn haar(t: f64) -> f64 {
    if (0.0..0.5).contains(&t) {
        1.0
    } else if (0.5..1.0).contains(&t) {
        -1.0
    } else {
        0.0
    }
}

/// Scaled and shifted Haar wavelet `2^{j/2} ψ(2^j t − k)`, orthonormal on `[0, 1)`:
/// level `j = 0` is the mother wavelet, `j = 1, k = 0, 1` its two half-width copies.
pub fn haar_wavelet(t: f64, j: i32, k: f64) -> f64 {
    let s = 2f64.powi(j);
    s.sqrt() * haar(s * t - k)
}

/// The Mexican hat (Ricker) wavelet `(1 − t²) e^{−t²/2}`, the negative second
/// derivative of a Gaussian.
pub fn mexican_hat(t: f64) -> f64 {
    (1.0 - t * t) * (-t * t / 2.0).exp()
}

/// Detail coefficients of one level of a 2-D wavelet transform.
#[derive(Clone, Debug, PartialEq)]
pub struct Details2 {
    /// `cH`: detail across rows, approximation across columns (responds to
    /// horizontal edges).
    pub horizontal: Mat,
    /// `cV`: approximation across rows, detail across columns (vertical edges).
    pub vertical: Mat,
    /// `cD`: detail in both directions.
    pub diagonal: Mat,
}

/// Multilevel 2-D Haar wavelet coefficients, as from `pywt.wavedec2(x, 'db1', level)`.
#[derive(Clone, Debug, PartialEq)]
pub struct HaarCoeffs2 {
    /// Approximation at the coarsest level.
    pub approx: Mat,
    /// Details from the coarsest level to the finest (the same order as `PyWavelets`).
    pub details: Vec<Details2>,
    shape: (usize, usize),
}

/// Multilevel 2-D Haar decomposition of `x` with `levels` levels.
///
/// # Panics
///
/// If `levels` is zero or a level would reach a dimension of size zero.
pub fn haar_wavedec2(x: MatRef<'_>, levels: usize) -> HaarCoeffs2 {
    assert!(levels > 0, "need at least one level");
    assert!(x.nrows() > 0 && x.ncols() > 0, "empty matrix");
    let mut approx = x.to_owned();
    let mut details = Vec::with_capacity(levels);
    for _ in 0..levels {
        let (a, d) = dwt2(approx.as_ref());
        approx = a;
        details.push(d);
    }
    details.reverse();
    HaarCoeffs2 {
        approx,
        details,
        shape: (x.nrows(), x.ncols()),
    }
}

impl HaarCoeffs2 {
    /// Number of levels.
    pub fn levels(&self) -> usize {
        self.details.len()
    }

    /// Shape of the matrix that was decomposed.
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// Invert the transform. The result has the original shape (odd dimensions are
    /// trimmed where `PyWavelets` would return one extra row or column).
    pub fn reconstruct(&self) -> Mat {
        let mut a = self.approx.clone();
        for d in &self.details {
            let (r, c) = (d.horizontal.nrows(), d.horizontal.ncols());
            // A reconstructed odd level is one sample too long: trim to the details.
            if (a.nrows(), a.ncols()) != (r, c) {
                a = a.as_ref().submatrix(0, 0, r, c).to_owned();
            }
            a = idwt2(a.as_ref(), d);
        }
        a.as_ref()
            .submatrix(0, 0, self.shape.0, self.shape.1)
            .to_owned()
    }

    /// Every coefficient matrix, approximation first, then each level's
    /// `(horizontal, vertical, diagonal)` from coarse to fine.
    pub fn matrices(&self) -> impl Iterator<Item = &Mat> {
        std::iter::once(&self.approx).chain(
            self.details
                .iter()
                .flat_map(|d| [&d.horizontal, &d.vertical, &d.diagonal]),
        )
    }

    /// Mutable version of [`matrices`](Self::matrices).
    pub fn matrices_mut(&mut self) -> impl Iterator<Item = &mut Mat> {
        std::iter::once(&mut self.approx).chain(
            self.details
                .iter_mut()
                .flat_map(|d| [&mut d.horizontal, &mut d.vertical, &mut d.diagonal]),
        )
    }

    /// Total number of coefficients.
    pub fn len(&self) -> usize {
        self.matrices().map(|m| m.nrows() * m.ncols()).sum()
    }

    /// Whether there are no coefficients (never true for a decomposed matrix).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Keep the largest `keep` fraction of all coefficients by magnitude and zero
    /// the rest (Fig. 2.27). Returns the number kept.
    ///
    /// The threshold is taken over the coefficients themselves. The book's notebook
    /// sorts the padded `coeffs_to_array` output instead, which for odd sizes adds a
    /// few zeros and shifts the threshold very slightly.
    pub fn compress(&mut self, keep: f64) -> usize {
        let mags = self
            .matrices()
            .flat_map(|m| m.col_iter().flat_map(|c| c.iter().map(|v| v.abs())))
            .collect::<Vec<_>>();
        let thresh = keep_threshold(mags, keep);
        let mut kept = 0;
        for m in self.matrices_mut() {
            for j in 0..m.ncols() {
                for i in 0..m.nrows() {
                    if m[(i, j)].abs() > thresh {
                        kept += 1;
                    } else {
                        m[(i, j)] = 0.0;
                    }
                }
            }
        }
        kept
    }

    /// All coefficients tiled into one matrix, laid out like `pywt.coeffs_to_array`:
    /// the approximation top-left, then for each level (coarse to fine) the vertical
    /// details to the right, horizontal below, diagonal bottom-right. Unused cells
    /// (from odd sizes) are zero.
    pub fn to_array(&self) -> Mat {
        let mut arr = self.approx.clone();
        for d in &self.details {
            let (ha, wa) = (arr.nrows(), arr.ncols());
            let (h, w) = (d.horizontal.nrows(), d.horizontal.ncols());
            let mut next = Mat::zeros(ha + h, wa + w);
            next.as_mut().submatrix_mut(0, 0, ha, wa).copy_from(&arr);
            next.as_mut()
                .submatrix_mut(0, wa, h, w)
                .copy_from(&d.vertical);
            next.as_mut()
                .submatrix_mut(ha, 0, h, w)
                .copy_from(&d.horizontal);
            next.as_mut()
                .submatrix_mut(ha, wa, h, w)
                .copy_from(&d.diagonal);
            arr = next;
        }
        arr
    }
}

/// Decompose and reconstruct after keeping the largest `keep` fraction of Haar
/// coefficients: wavelet image compression in one call.
pub fn haar_compress(x: MatRef<'_>, levels: usize, keep: f64) -> Mat {
    let mut c = haar_wavedec2(x, levels);
    c.compress(keep);
    c.reconstruct()
}

/// One Haar level of a 1-D signal: `(approximation, detail)`, each `⌈n/2⌉` long.
fn dwt(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    x.chunks(2)
        .map(|p| {
            // Symmetric extension: an unpaired last sample pairs with itself.
            let (u, v) = (p[0], *p.get(1).unwrap_or(&p[0]));
            // `c·u ± c·v` rather than `c·(u ± v)`: the same rounding as PyWavelets'
            // filter convolution, so exactly tied coefficients compress identically.
            let (cu, cv) = (FRAC_1_SQRT_2 * u, FRAC_1_SQRT_2 * v);
            (cu + cv, cu - cv)
        })
        .unzip()
}

/// Inverse of [`dwt`]: `2·len` samples.
fn idwt(a: &[f64], d: &[f64]) -> Vec<f64> {
    a.iter()
        .zip(d)
        .flat_map(|(&a, &d)| {
            let (ca, cd) = (FRAC_1_SQRT_2 * a, FRAC_1_SQRT_2 * d);
            [ca + cd, ca - cd]
        })
        .collect()
}

/// Apply [`dwt`] to every row (`axis = 1`) or every column (`axis = 0`).
fn dwt_axis(x: MatRef<'_>, axis: usize) -> (Mat, Mat) {
    let (r, c) = (x.nrows(), x.ncols());
    if axis == 0 {
        let h = r.div_ceil(2);
        let (mut lo, mut hi) = (Mat::zeros(h, c), Mat::zeros(h, c));
        for j in 0..c {
            let col: Vec<f64> = x.col(j).iter().copied().collect();
            let (a, d) = dwt(&col);
            for i in 0..h {
                lo[(i, j)] = a[i];
                hi[(i, j)] = d[i];
            }
        }
        (lo, hi)
    } else {
        let w = c.div_ceil(2);
        let (mut lo, mut hi) = (Mat::zeros(r, w), Mat::zeros(r, w));
        for i in 0..r {
            let row: Vec<f64> = x.row(i).iter().copied().collect();
            let (a, d) = dwt(&row);
            for j in 0..w {
                lo[(i, j)] = a[j];
                hi[(i, j)] = d[j];
            }
        }
        (lo, hi)
    }
}

/// Inverse of [`dwt_axis`].
fn idwt_axis(lo: MatRef<'_>, hi: MatRef<'_>, axis: usize) -> Mat {
    let (r, c) = (lo.nrows(), lo.ncols());
    if axis == 0 {
        let mut out = Mat::zeros(2 * r, c);
        for j in 0..c {
            let a: Vec<f64> = lo.col(j).iter().copied().collect();
            let d: Vec<f64> = hi.col(j).iter().copied().collect();
            for (i, v) in idwt(&a, &d).into_iter().enumerate() {
                out[(i, j)] = v;
            }
        }
        out
    } else {
        let mut out = Mat::zeros(r, 2 * c);
        for i in 0..r {
            let a: Vec<f64> = lo.row(i).iter().copied().collect();
            let d: Vec<f64> = hi.row(i).iter().copied().collect();
            for (j, v) in idwt(&a, &d).into_iter().enumerate() {
                out[(i, j)] = v;
            }
        }
        out
    }
}

// Columns first, then rows: PyWavelets' axis order, which fixes the rounding.
fn dwt2(x: MatRef<'_>) -> (Mat, Details2) {
    let (lo0, hi0) = dwt_axis(x, 0);
    let (approx, vertical) = dwt_axis(lo0.as_ref(), 1);
    let (horizontal, diagonal) = dwt_axis(hi0.as_ref(), 1);
    (
        approx,
        Details2 {
            horizontal,
            vertical,
            diagonal,
        },
    )
}

fn idwt2(approx: MatRef<'_>, d: &Details2) -> Mat {
    let lo0 = idwt_axis(approx, d.vertical.as_ref(), 1);
    let hi0 = idwt_axis(d.horizontal.as_ref(), d.diagonal.as_ref(), 1);
    idwt_axis(lo0.as_ref(), hi0.as_ref(), 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn haar_family_is_orthonormal() {
        let n = 1024;
        let t: Vec<f64> = (0..n)
            .map(|i| (f64::from(i) + 0.5) / f64::from(n))
            .collect();
        let fam = [(0, 0.0), (1, 0.0), (1, 1.0), (2, 3.0)];
        for (a, &(ja, ka)) in fam.iter().enumerate() {
            for &(jb, kb) in &fam[a..] {
                let ip: f64 = t
                    .iter()
                    .map(|&s| haar_wavelet(s, ja, ka) * haar_wavelet(s, jb, kb))
                    .sum::<f64>()
                    / f64::from(n);
                let want = if (ja, ka) == (jb, kb) { 1.0 } else { 0.0 };
                assert_relative_eq!(ip, want, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn odd_length_dwt_matches_pywt() {
        // pywt.dwt([1, 2, 3, 4, 5], 'db1')
        let (a, d) = dwt(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let s = FRAC_1_SQRT_2;
        for (got, want) in a.iter().zip([3.0 * s, 7.0 * s, 10.0 * s]) {
            assert_relative_eq!(*got, want, epsilon = 1e-15);
        }
        for (got, want) in d.iter().zip([-s, -s, 0.0]) {
            assert_relative_eq!(*got, want, epsilon = 1e-15);
        }
    }

    #[test]
    fn perfect_reconstruction_odd_shape() {
        let x = Mat::from_fn(13, 10, |i, j| ((i * 7 + j * 3) % 5) as f64 - 0.3 * i as f64);
        let c = haar_wavedec2(x.as_ref(), 3);
        assert_eq!((c.approx.nrows(), c.approx.ncols()), (2, 2));
        let back = c.reconstruct();
        assert_eq!((back.nrows(), back.ncols()), (13, 10));
        for j in 0..10 {
            for i in 0..13 {
                assert_relative_eq!(back[(i, j)], x[(i, j)], epsilon = 1e-12);
            }
        }
        // Layout size matches pywt.coeffs_to_array for this shape: (2+2+4+7, 2+2+3+5).
        let arr = c.to_array();
        assert_eq!((arr.nrows(), arr.ncols()), (15, 12));
    }

    #[test]
    fn energy_preserved_for_even_shapes() {
        let x = Mat::from_fn(16, 8, |i, j| (i as f64 * 0.4).sin() + (j as f64).sqrt());
        let c = haar_wavedec2(x.as_ref(), 2);
        let e = |m: &Mat| {
            m.col_iter()
                .flat_map(|c| c.iter().map(|v| v * v).collect::<Vec<_>>())
                .sum::<f64>()
        };
        let total: f64 = c.matrices().map(e).sum();
        assert_relative_eq!(total, e(&x), epsilon = 1e-10);
    }
}
