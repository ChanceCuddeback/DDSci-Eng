//! Image filtering and resampling, following `scipy.ndimage` and `skimage.transform`
//! so downsampled images match the book's notebooks.
//!
//! Boundaries use `scipy.ndimage`'s `mirror` mode: `… 2 1 | 0 1 2 … n−1 | n−2 …`
//! (reflection about the edge sample, which is not repeated).

#![expect(
    clippy::cast_possible_wrap,
    reason = "pixel indices and offsets are far below isize::MAX"
)]

use crate::{Mat, MatRef};

/// Mirror an index into `0..n` (`scipy.ndimage` mode `mirror`).
fn mirror(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let k = i.rem_euclid(period);
    (if k < n as isize { k } else { period - k }) as usize
}

/// Normalized Gaussian taps `exp(−x²/2σ²)` for `x = −r..=r`, `r = ⌊4σ + ½⌋`
/// (`scipy.ndimage.gaussian_filter1d` with its default `truncate = 4`).
fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    #[expect(clippy::cast_possible_truncation, reason = "radius of a finite σ")]
    let r = (4.0 * sigma + 0.5) as isize;
    let w: Vec<f64> = (-r..=r)
        .map(|x| (-0.5 / (sigma * sigma) * (x * x) as f64).exp())
        .collect();
    let s: f64 = w.iter().sum();
    w.into_iter().map(|v| v / s).collect()
}

/// Correlate every column (`axis = 0`) or row (`axis = 1`) with `taps`.
fn filter_axis(m: MatRef<'_>, taps: &[f64], axis: usize) -> Mat {
    let r = (taps.len() / 2) as isize;
    let (nr, nc) = (m.nrows(), m.ncols());
    Mat::from_fn(nr, nc, |i, j| {
        taps.iter()
            .enumerate()
            .map(|(t, w)| {
                let d = t as isize - r;
                if axis == 0 {
                    w * m[(mirror(i as isize + d, nr), j)]
                } else {
                    w * m[(i, mirror(j as isize + d, nc))]
                }
            })
            .sum()
    })
}

/// Separable Gaussian blur with standard deviations `(sigma_rows, sigma_cols)`,
/// as `scipy.ndimage.gaussian_filter(m, (σr, σc), mode="mirror")`. A zero σ leaves
/// that axis untouched.
pub fn gaussian_filter(m: MatRef<'_>, sigma_rows: f64, sigma_cols: f64) -> Mat {
    let mut out = m.to_owned();
    if sigma_rows > 0.0 {
        out = filter_axis(out.as_ref(), &gaussian_kernel(sigma_rows), 0);
    }
    if sigma_cols > 0.0 {
        out = filter_axis(out.as_ref(), &gaussian_kernel(sigma_cols), 1);
    }
    out
}

/// Linear-interpolation weights for resampling `n_in` samples to `n_out`, aligning
/// pixel edges (`grid_mode=True`): output `o` samples input coordinate
/// `(o + ½) n_in / n_out − ½`.
fn linear_taps(n_in: usize, n_out: usize) -> Vec<(usize, usize, f64)> {
    let scale = n_in as f64 / n_out as f64;
    (0..n_out)
        .map(|o| {
            let c = (o as f64 + 0.5).mul_add(scale, -0.5);
            let f = c.floor();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "floor of a pixel coordinate"
            )]
            let i0 = f as isize;
            (mirror(i0, n_in), mirror(i0 + 1, n_in), c - f)
        })
        .collect()
}

/// Resize to `rows × cols` the way `skimage.transform.resize(m, (rows, cols))` does
/// with its defaults for a float image (`order=1`, `mode="reflect"`, `clip=True`,
/// anti-aliasing when shrinking): a Gaussian blur with `σ = max(0, (factor − 1)/2)`
/// per axis, bilinear resampling, then clipping to the input's range.
///
/// # Panics
///
/// If the input or requested size is empty.
pub fn resize(m: MatRef<'_>, rows: usize, cols: usize) -> Mat {
    let (nr, nc) = (m.nrows(), m.ncols());
    assert!(
        nr > 0 && nc > 0 && rows > 0 && cols > 0,
        "empty image or size"
    );
    let sr = (nr as f64 / rows as f64 - 1.0).max(0.0) / 2.0;
    let sc = (nc as f64 / cols as f64 - 1.0).max(0.0) / 2.0;
    let blurred = gaussian_filter(m, sr, sc);
    let (ti, tj) = (linear_taps(nr, rows), linear_taps(nc, cols));
    let (lo, hi) = crate::linalg::min_max(m).expect("non-empty");
    Mat::from_fn(rows, cols, |i, j| {
        let (i0, i1, a) = ti[i];
        let (j0, j1, b) = tj[j];
        let top = (1.0 - b) * blurred[(i0, j0)] + b * blurred[(i0, j1)];
        let bottom = (1.0 - b) * blurred[(i1, j0)] + b * blurred[(i1, j1)];
        ((1.0 - a) * top + a * bottom).clamp(lo, hi)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn mirror_reflects_without_repeating_the_edge() {
        let got: Vec<usize> = (-3..7).map(|i| mirror(i, 4)).collect();
        assert_eq!(got, [3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
    }

    #[test]
    fn blur_preserves_constants_and_mass_of_interior_spike() {
        let c = Mat::from_fn(9, 7, |_, _| 3.0);
        let b = gaussian_filter(c.as_ref(), 1.2, 0.7);
        for v in crate::linalg::entries(b.as_ref()) {
            assert_relative_eq!(v, 3.0, epsilon = 1e-14);
        }
        let mut s = Mat::zeros(31, 1);
        s[(15, 0)] = 1.0;
        let b = gaussian_filter(s.as_ref(), 2.0, 0.0);
        let total: f64 = crate::linalg::entries(b.as_ref()).sum();
        assert_relative_eq!(total, 1.0, epsilon = 1e-14);
    }

    #[test]
    fn halving_a_linear_ramp_samples_pixel_centres() {
        // No blur along the columns (factor 1); rows halve: centres at 0.5, 2.5, 4.5.
        let m = Mat::from_fn(6, 3, |i, _| i as f64);
        let taps = linear_taps(6, 3);
        assert_eq!((taps[1].0, taps[1].1), (2, 3));
        assert_relative_eq!(taps[1].2, 0.5);
        let r = resize(m.as_ref(), 3, 3);
        // The blur (σ = 0.5) is symmetric, so a ramp stays a ramp away from the edges.
        assert_relative_eq!(r[(1, 0)], 2.5, epsilon = 1e-12);
    }
}
