//! Discrete Fourier transforms in one and two dimensions (Sections 2.2 and 2.6).
//!
//! Conventions follow `NumPy` and MATLAB: the forward transform is unnormalized,
//! the inverse carries the `1/n` factor, and frequencies come in "FFT order"
//! (zero first, negative frequencies in the second half) until [`fftshift`]ed.

use std::f64::consts::PI;

use rustfft::FftPlanner;
use skeg_lab_core::{C64, Mat, MatRef};

/// Complex matrix, used for 2-D spectra.
pub type CMat = skeg_lab_core::faer::Mat<C64>;

/// Forward DFT of a real signal.
pub fn fft(x: &[f64]) -> Vec<C64> {
    let mut buf: Vec<C64> = x.iter().map(|&v| C64::new(v, 0.0)).collect();
    fft_in_place(&mut buf);
    buf
}

/// Forward DFT in place.
pub fn fft_in_place(buf: &mut [C64]) {
    FftPlanner::new().plan_fft_forward(buf.len()).process(buf);
}

/// Inverse DFT, normalized by `1/n` so `ifft(fft(x)) == x`.
pub fn ifft(x: &[C64]) -> Vec<C64> {
    let mut buf = x.to_vec();
    ifft_in_place(&mut buf);
    buf
}

/// Inverse DFT in place, normalized by `1/n`.
pub fn ifft_in_place(buf: &mut [C64]) {
    FftPlanner::new().plan_fft_inverse(buf.len()).process(buf);
    let n = buf.len() as f64;
    for c in buf {
        *c /= n;
    }
}

/// Power spectral density `|f̂_k|² / n` (the book's Eq. 2.40 normalization).
pub fn psd(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    fft(x).iter().map(|c| c.norm_sqr() / n).collect()
}

/// Sample frequencies (cycles per unit time) for an `n`-point DFT with spacing `dt`,
/// in FFT order: `[0, 1, ..., ⌈n/2⌉-1, -⌊n/2⌋, ..., -1] / (n dt)` (like `np.fft.fftfreq`).
pub fn fftfreq(n: usize, dt: f64) -> Vec<f64> {
    let half = n.div_ceil(2);
    (0..n)
        .map(|k| {
            if k < half {
                k as f64
            } else {
                k as f64 - n as f64
            }
        })
        .map(|k| k / (n as f64 * dt))
        .collect()
}

/// Move the zero-frequency entry to the center (like `np.fft.fftshift`).
pub fn fftshift<T: Clone>(x: &[T]) -> Vec<T> {
    let mut v = x.to_vec();
    v.rotate_right(x.len() / 2);
    v
}

/// Undo [`fftshift`] (like `np.fft.ifftshift`; differs from it for odd lengths).
pub fn ifftshift<T: Clone>(x: &[T]) -> Vec<T> {
    let mut v = x.to_vec();
    v.rotate_left(x.len() / 2);
    v
}

/// The `n × n` DFT matrix `F[j, k] = ωʲᵏ` with `ω = e^{-2πi/n}` (Eq. 2.27), so that
/// `F x = fft(x)`. `O(n²)`: for illustration only; use [`fft`] for transforms.
pub fn dft_matrix(n: usize) -> CMat {
    // Reduce j*k mod n before taking the angle so large exponents stay accurate.
    CMat::from_fn(n, n, |j, k| {
        let jk = (j * k) % n;
        C64::cis(-2.0 * PI * jk as f64 / n as f64)
    })
}

/// 2-D DFT of a real matrix: a 1-D FFT down every column, then along every row
/// (like `np.fft.fft2`).
pub fn fft2(x: MatRef<'_>) -> CMat {
    let mut out = CMat::from_fn(x.nrows(), x.ncols(), |i, j| C64::new(x[(i, j)], 0.0));
    transform2(&mut out, false);
    out
}

/// Inverse 2-D DFT, normalized by `1 / (rows · cols)` (like `np.fft.ifft2`).
pub fn ifft2(x: &CMat) -> CMat {
    let mut out = x.clone();
    transform2(&mut out, true);
    out
}

/// Real part of [`ifft2`]: the inverse of a spectrum known (or forced) to come from
/// a real signal.
pub fn ifft2_real(x: &CMat) -> Mat {
    let z = ifft2(x);
    Mat::from_fn(z.nrows(), z.ncols(), |i, j| z[(i, j)].re)
}

/// [`fftshift`] along both axes: the zero frequency moves to `(rows/2, cols/2)`.
pub fn fftshift2<T: Copy>(x: &skeg_lab_core::faer::Mat<T>) -> skeg_lab_core::faer::Mat<T> {
    let (r, c) = (x.nrows(), x.ncols());
    skeg_lab_core::faer::Mat::from_fn(r, c, |i, j| x[((i + r - r / 2) % r, (j + c - c / 2) % c)])
}

/// `ln(|z| + offset)` entrywise: the usual way to look at a 2-D spectrum.
pub fn log_magnitude(x: &CMat, offset: f64) -> Mat {
    Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
        (x[(i, j)].norm() + offset).ln()
    })
}

/// Signed integer frequency index of DFT bin `k` out of `n` (`k` for `k < ⌈n/2⌉`,
/// `k − n` above), i.e. `fftfreq(n, 1/n)[k]`.
pub(crate) fn signed_index(k: usize, n: usize) -> f64 {
    if k < n.div_ceil(2) {
        k as f64
    } else {
        k as f64 - n as f64
    }
}

fn transform2(m: &mut CMat, inverse: bool) {
    let (r, c) = (m.nrows(), m.ncols());
    let mut planner = FftPlanner::new();
    let (col_plan, row_plan) = if inverse {
        (planner.plan_fft_inverse(r), planner.plan_fft_inverse(c))
    } else {
        (planner.plan_fft_forward(r), planner.plan_fft_forward(c))
    };
    // Columns are contiguous in faer's column-major storage.
    let mut col = vec![C64::new(0.0, 0.0); r];
    for j in 0..c {
        for (i, v) in col.iter_mut().enumerate() {
            *v = m[(i, j)];
        }
        col_plan.process(&mut col);
        for (i, v) in col.iter().enumerate() {
            m[(i, j)] = *v;
        }
    }
    let mut row = vec![C64::new(0.0, 0.0); c];
    for i in 0..r {
        for (j, v) in row.iter_mut().enumerate() {
            *v = m[(i, j)];
        }
        row_plan.process(&mut row);
        for (j, v) in row.iter().enumerate() {
            m[(i, j)] = *v;
        }
    }
    if inverse {
        let scale = (r * c) as f64;
        for j in 0..c {
            for i in 0..r {
                m[(i, j)] /= scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn round_trip() {
        let x: Vec<f64> = (0..37)
            .map(|i| (f64::from(i) * 0.3).sin() + 0.1 * f64::from(i))
            .collect();
        let back = ifft(&fft(&x));
        for (a, b) in x.iter().zip(&back) {
            assert_relative_eq!(*a, b.re, epsilon = 1e-12);
        }
    }

    #[test]
    fn fftfreq_matches_numpy() {
        assert_eq!(fftfreq(4, 0.5), vec![0.0, 0.5, -1.0, -0.5]);
        assert_eq!(fftfreq(5, 1.0), vec![0.0, 0.2, 0.4, -0.4, -0.2]);
    }

    #[test]
    fn shifts_match_numpy() {
        assert_eq!(fftshift(&[0, 1, 2, 3, 4]), vec![3, 4, 0, 1, 2]);
        assert_eq!(fftshift(&[0, 1, 2, 3]), vec![2, 3, 0, 1]);
        assert_eq!(ifftshift(&fftshift(&[0, 1, 2, 3, 4])), vec![0, 1, 2, 3, 4]);
        let m = skeg_lab_core::faer::Mat::from_fn(3, 4, |i, j| 10 * i + j);
        let s = fftshift2(&m);
        // Zero frequency (0, 0) lands at (rows/2, cols/2).
        assert_eq!(s[(1, 2)], 0);
    }

    #[test]
    fn dft_matrix_equals_fft() {
        let n = 16;
        let x: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.7).cos() + 0.2).collect();
        let f = dft_matrix(n as usize);
        let fx = fft(&x);
        for (j, want) in fx.iter().enumerate() {
            let got: C64 = (0..n as usize).map(|k| f[(j, k)] * x[k]).sum();
            assert_relative_eq!(got.re, want.re, epsilon = 1e-10);
            assert_relative_eq!(got.im, want.im, epsilon = 1e-10);
        }
    }

    #[test]
    fn fft2_separable_and_invertible() {
        let x = Mat::from_fn(6, 5, |i, j| ((i * 3 + j * 7) % 11) as f64);
        let big = fft2(x.as_ref());
        // Entry (0, 0) is the sum of all elements.
        let total: f64 = (0..6)
            .flat_map(|i| (0..5).map(move |j| (i, j)))
            .map(|p| x[p])
            .sum();
        assert_relative_eq!(big[(0, 0)].re, total, epsilon = 1e-10);
        // Row 0 of the 2-D FFT is the FFT of the column sums.
        let colsum: Vec<f64> = (0..5).map(|j| (0..6).map(|i| x[(i, j)]).sum()).collect();
        for (j, c) in fft(&colsum).iter().enumerate() {
            assert_relative_eq!(big[(0, j)].re, c.re, epsilon = 1e-10);
            assert_relative_eq!(big[(0, j)].im, c.im, epsilon = 1e-10);
        }
        let back = ifft2_real(&big);
        for j in 0..5 {
            for i in 0..6 {
                assert_relative_eq!(back[(i, j)], x[(i, j)], epsilon = 1e-10);
            }
        }
    }
}
