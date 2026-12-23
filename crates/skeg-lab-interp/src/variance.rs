//! Maximal-variance measurement candidates (Sec. 12.4, after Karniadakis and
//! co-workers): place sensors where the modes have their extrema.
//!
//! * [`mode_maxima`]: the row of the largest entry of each mode (Code 12.6);
//! * [`mode_minima`]: the row of the smallest entry of each mode (Code 12.7);
//! * [`local_extrema`]: every interior local maximum and minimum of each mode
//!   (Code 12.8), the candidate pool from which the book draws random subsets.

use skeg_lab_core::MatRef;

/// Row of the largest entry of each column (Code 12.6, `[s1,n1] = max(yharm(:,j))`).
///
/// Entries within `rtol · max|ψ_k|` of the maximum count as ties, and ties go to the
/// lowest row, like MATLAB's `max`. With `rtol = 0` this is a plain `argmax`. A
/// small tolerance matters for symmetric modes, whose mirror-image maxima are equal in
/// exact arithmetic: which one rounding makes larger is otherwise an accident.
pub fn mode_maxima(psi: MatRef<'_>, rtol: f64) -> Vec<usize> {
    psi.col_iter()
        .map(|c| arg_extreme(&c.iter().copied().collect::<Vec<_>>(), 1.0, rtol))
        .collect()
}

/// Row of the smallest entry of each column (Code 12.7), with ties within
/// `rtol · max|ψ_k|` going to the lowest row as in [`mode_maxima`].
pub fn mode_minima(psi: MatRef<'_>, rtol: f64) -> Vec<usize> {
    psi.col_iter()
        .map(|c| arg_extreme(&c.iter().copied().collect::<Vec<_>>(), -1.0, rtol))
        .collect()
}

/// First index whose `sign · value` is within `rtol · max|value|` of the largest.
fn arg_extreme(values: &[f64], sign: f64, rtol: f64) -> usize {
    let scale = values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    let best = values
        .iter()
        .map(|v| sign * v)
        .fold(f64::NEG_INFINITY, f64::max);
    values
        .iter()
        .map(|v| sign * v)
        .position(|v| v >= best - rtol * scale)
        .unwrap_or(0)
}

/// Interior local extrema of every mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeExtrema {
    /// `maxima[k]`: rows `i` (with `0 < i < n − 1`) where mode `k` exceeds both
    /// neighbours, in increasing order.
    pub maxima: Vec<Vec<usize>>,
    /// `minima[k]`: rows where mode `k` is below both neighbours.
    pub minima: Vec<Vec<usize>>,
}

impl ModeExtrema {
    /// All extrema in the book's order `[nmax nmin]`: the maxima of every mode, then
    /// the minima of every mode. Rows shared by several modes appear once per mode,
    /// as in Code 12.8.
    pub fn pooled(&self) -> Vec<usize> {
        self.maxima
            .iter()
            .flatten()
            .chain(self.minima.iter().flatten())
            .copied()
            .collect()
    }

    /// Extrema of mode `k`: its maxima followed by its minima (`[nmaxt nmint]`).
    pub fn of_mode(&self, k: usize) -> Vec<usize> {
        self.maxima[k]
            .iter()
            .chain(&self.minima[k])
            .copied()
            .collect()
    }
}

/// Strict interior local maxima and minima of each column, found by comparing each
/// entry with its two neighbours (Code 12.8). This assumes the modes are smooth on
/// the grid; plateaus (equal neighbours) are not reported.
pub fn local_extrema(psi: MatRef<'_>) -> ModeExtrema {
    let n = psi.nrows();
    let mut maxima = Vec::with_capacity(psi.ncols());
    let mut minima = Vec::with_capacity(psi.ncols());
    for c in psi.col_iter() {
        let (mut mx, mut mn) = (Vec::new(), Vec::new());
        for i in 1..n.saturating_sub(1) {
            let (l, v, r) = (c[i - 1], c[i], c[i + 1]);
            if v > l && v > r {
                mx.push(i);
            }
            if v < l && v < r {
                mn.push(i);
            }
        }
        maxima.push(mx);
        minima.push(mn);
    }
    ModeExtrema { maxima, minima }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_lab_core::Mat;

    #[test]
    fn extrema_of_cosines() {
        // cos(k π i / (n-1)) on n = 21 points: mode 2 has a maximum at both ends
        // (not interior) and a minimum at the centre.
        let n = 21;
        let psi = Mat::from_fn(n, 3, |i, k| {
            (k as f64 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()
        });
        let e = local_extrema(psi.as_ref());
        assert!(e.maxima[0].is_empty() && e.minima[0].is_empty());
        assert!(e.maxima[1].is_empty() && e.minima[1].is_empty());
        assert_eq!(e.minima[2], vec![10]);
        assert!(e.maxima[2].is_empty());
        assert_eq!(e.pooled(), vec![10]);
        assert_eq!(e.of_mode(2), vec![10]);
        assert_eq!(mode_maxima(psi.as_ref(), 0.0), vec![0, 0, 0]);
        assert_eq!(mode_minima(psi.as_ref(), 0.0), vec![0, 20, 10]);
        // A rounding-level difference between mirror-image peaks is a tie with rtol.
        let bumps = Mat::from_fn(5, 1, |i, _| [0.0, 1.0, 0.0, 1.0 + 1e-12, 0.0][i]);
        assert_eq!(mode_maxima(bumps.as_ref(), 0.0), vec![3]);
        assert_eq!(mode_maxima(bumps.as_ref(), 1e-9), vec![1]);
    }
}
