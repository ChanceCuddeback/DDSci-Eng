//! Greedy gappy measurement placement (Sec. 12.3, after Willcox 2006).
//!
//! Sensors are placed one at a time. At each step every row without a sensor is
//! tried, the gappy matrix `M` (see [`crate::gappy`]) is formed with that extra
//! sensor, and the row with the best score is kept:
//!
//! * [`Criterion::MinCondition`]: minimize `κ(M)` (Code 12.5, Figs. 12.8–12.10);
//! * [`Criterion::MaxDiagonal`]: maximize `Σ diag(M) − Σ offdiag(M) = 2 tr M − Σ M_jk`,
//!   a cheap proxy for `M ≈ I` (Fig. 12.11).
//!
//! Until `r` sensors are placed (for `r` modes), `M` has rank below `r` and its
//! condition number is limited only by rounding (about `10¹⁶`–`10¹⁸`), so the first
//! `r − 1` choices of [`Criterion::MinCondition`] depend on round-off. The book notes
//! this; the choices made here can therefore differ from MATLAB's or `NumPy`'s for those
//! steps even though the algorithm is the same.

use skeg_lab_core::linalg::cond;
use skeg_lab_core::{Error, Mat, MatRef, Result};

use crate::{check_indices, check_weights};

/// Score used to rank candidate sensor locations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Criterion {
    /// Minimize the 2-norm condition number `κ(M)` (Code 12.5).
    MinCondition,
    /// Maximize the sum of the diagonal of `M` minus the sum of its off-diagonal
    /// entries, `2 tr M − Σ_jk M_jk` (Sec. 12.3, "Proxy measures").
    MaxDiagonal,
}

impl Criterion {
    fn score(self, m: MatRef<'_>) -> Result<f64> {
        match self {
            Self::MinCondition => cond(m),
            Self::MaxDiagonal => {
                let trace: f64 = (0..m.nrows()).map(|i| m[(i, i)]).sum();
                let total: f64 = m.col_iter().flat_map(|c| c.iter().copied()).sum();
                Ok(2.0 * trace - total)
            }
        }
    }

    /// `true` if score `a` is strictly better than `b`.
    fn better(self, a: f64, b: f64) -> bool {
        match self {
            Self::MinCondition => a < b,
            Self::MaxDiagonal => a > b,
        }
    }
}

/// Outcome of [`greedy_placement`].
#[derive(Clone, Debug)]
pub struct GreedyPlacement {
    /// Sensor rows in the order they were placed.
    pub sensors: Vec<usize>,
    /// Score of the chosen configuration after each placement (`κ(M)` or the
    /// diagonal-dominance proxy).
    pub scores: Vec<f64>,
    /// Score of every candidate row at each step (length `n`; `NaN` for rows that
    /// already hold a sensor). Step `k` is the curve the book draws in panel `k` of
    /// Fig. 12.8.
    pub candidates: Vec<Vec<f64>>,
}

/// Score of adding one sensor at each row to the existing set `current`: entry `i` is
/// the score of `M` built from `current ∪ {i}`, or `NaN` if `i ∈ current`.
///
/// # Errors
///
/// [`Error::Dimension`] for an index out of range or `weights` of the wrong length;
/// [`Error::Svd`] if a condition number cannot be computed.
pub fn candidate_scores(
    psi: MatRef<'_>,
    current: &[usize],
    weights: Option<&[f64]>,
    criterion: Criterion,
) -> Result<Vec<f64>> {
    let n = psi.nrows();
    check_indices(current, n)?;
    check_weights(weights, n)?;
    let base = crate::gappy::gappy_matrix(psi, current, weights)?;
    let mut taken = vec![false; n];
    for &i in current {
        taken[i] = true;
    }
    let r = psi.ncols();
    let mut m = Mat::zeros(r, r);
    (0..n)
        .map(|i| {
            if taken[i] {
                return Ok(f64::NAN);
            }
            let w = weights.map_or(1.0, |w| w[i]);
            for j in 0..r {
                for k in 0..r {
                    m[(j, k)] = base[(j, k)] + w * psi[(i, j)] * psi[(i, k)];
                }
            }
            criterion.score(m.as_ref())
        })
        .collect()
}

/// Place `count` sensors greedily, one at a time, each at the free row with the best
/// [`Criterion`] score (ties go to the lowest row index, like `argmin`/`argmax`).
///
/// Unlike the book's Code 12.5 (and the notebook), which loops over `n − k`
/// candidates at step `k` and so never tries the last free row, every free row is
/// considered.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if `count` exceeds the number of rows; dimension and
/// SVD errors as in [`candidate_scores`].
pub fn greedy_placement(
    psi: MatRef<'_>,
    count: usize,
    weights: Option<&[f64]>,
    criterion: Criterion,
) -> Result<GreedyPlacement> {
    if count > psi.nrows() {
        return Err(Error::InvalidArgument(format!(
            "cannot place {count} sensors on {} rows",
            psi.nrows()
        )));
    }
    let mut sensors = Vec::with_capacity(count);
    let mut scores = Vec::with_capacity(count);
    let mut candidates = Vec::with_capacity(count);
    for _ in 0..count {
        let cand = candidate_scores(psi, &sensors, weights, criterion)?;
        let mut best: Option<(usize, f64)> = None;
        for (i, &s) in cand.iter().enumerate() {
            if s.is_nan() {
                continue;
            }
            if best.is_none_or(|(_, b)| criterion.better(s, b)) {
                best = Some((i, s));
            }
        }
        // count ≤ n always leaves a free row; NaN scores (failed SVDs) are the only way
        // to end up without a candidate.
        let (i, s) = best
            .ok_or_else(|| Error::InvalidArgument("no candidate row has a finite score".into()))?;
        sensors.push(i);
        scores.push(s);
        candidates.push(cand);
    }
    Ok(GreedyPlacement {
        sensors,
        scores,
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn basis(n: usize, r: usize) -> Mat {
        Mat::from_fn(n, r, |i, k| {
            let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
            (k as f64 * std::f64::consts::FRAC_PI_2 * (x + 1.0)).cos()
        })
    }

    #[test]
    fn min_condition_reaches_full_rank_and_decreases() {
        let psi = basis(41, 4);
        let g = greedy_placement(psi.as_ref(), 8, None, Criterion::MinCondition).unwrap();
        assert_eq!(g.sensors.len(), 8);
        let mut s = g.sensors.clone();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), 8, "sensors are distinct");
        // Before r = 4 sensors M is singular; after, κ is moderate. (Adding a sensor
        // can raise κ slightly, since σ_max grows too, so κ need not be monotone.)
        assert!(g.scores[2] > 1e10, "κ after 3 sensors: {}", g.scores[2]);
        assert!(g.scores[3] < 1e3, "κ after 4 sensors: {}", g.scores[3]);
        assert!(g.scores[7] < g.scores[3]);
        // Candidate scores at a step are NaN exactly at the occupied rows.
        let last = &g.candidates[7];
        assert_eq!(last.iter().filter(|v| v.is_nan()).count(), 7);
        let best = last
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .fold(f64::INFINITY, f64::min);
        assert_relative_eq!(best, g.scores[7]);
    }

    #[test]
    fn max_diagonal_score() {
        let m = Mat::from_fn(2, 2, |i, j| if i == j { 3.0 } else { 0.5 });
        assert_relative_eq!(Criterion::MaxDiagonal.score(m.as_ref()).unwrap(), 6.0 - 1.0);
        let psi = basis(21, 3);
        let g = greedy_placement(psi.as_ref(), 5, None, Criterion::MaxDiagonal).unwrap();
        for (cand, &s) in g.candidates.iter().zip(&g.scores) {
            let best = cand
                .iter()
                .copied()
                .filter(|v| !v.is_nan())
                .fold(f64::NEG_INFINITY, f64::max);
            assert_relative_eq!(best, s);
        }
        assert!(greedy_placement(psi.as_ref(), 22, None, Criterion::MaxDiagonal).is_err());
    }
}
