//! k-means clustering by Lloyd's algorithm (Sec. 5.3, Eq. 5.13, Codes 5.6–5.7).
//!
//! [`KMeans::lloyd`] iterates from given initial centers exactly as scikit-learn's
//! `KMeans(init=centers, n_init=1, algorithm="lloyd")` does: assign every point to
//! its nearest center (ties to the lower index), move each center to the mean of
//! its points, and stop when the labels stop changing or the squared center shift
//! falls below `tol · mean(var(X))`. [`KMeans::fit`] adds k-means++ seeding and
//! restarts, keeping the run with the lowest within-cluster sum of squares.

use rand::{Rng, RngExt};

use crate::small::sq_dist;
use skeg_lab_core::{Error, Mat, MatRef, Result};

/// Stopping rule and restarts for k-means.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KMeansOptions {
    /// Maximum Lloyd iterations per run (scikit-learn: 300).
    pub max_iter: usize,
    /// Relative tolerance on the squared center shift, scaled by the mean feature
    /// variance (scikit-learn: `1e-4`).
    pub tol: f64,
    /// Independent k-means++ starts for [`KMeans::fit`] (scikit-learn ≥ 1.4: 1).
    pub n_init: usize,
}

impl Default for KMeansOptions {
    fn default() -> Self {
        Self {
            max_iter: 300,
            tol: 1e-4,
            n_init: 1,
        }
    }
}

/// A fitted k-means clustering.
#[derive(Clone, Debug)]
pub struct KMeans {
    /// Cluster centers, `k × d`.
    pub centers: Mat,
    /// Cluster index of each training row.
    pub labels: Vec<usize>,
    /// Within-cluster sum of squared distances (the objective of Eq. 5.13).
    pub inertia: f64,
    /// Lloyd iterations performed.
    pub n_iter: usize,
    /// Centers before each iteration: `history[0]` is the initial guess and
    /// `history[t]` the centers after `t` updates (for plots like Fig. 5.10).
    pub history: Vec<Mat>,
}

impl KMeans {
    /// Lloyd's algorithm from the initial centers `init` (`k × d`).
    ///
    /// # Errors
    ///
    /// If `init` has a different number of columns from `x`, or `x` has fewer rows
    /// than there are clusters.
    pub fn lloyd(x: MatRef<'_>, init: MatRef<'_>, opts: &KMeansOptions) -> Result<Self> {
        let (n, d) = (x.nrows(), x.ncols());
        let k = init.nrows();
        if init.ncols() != d {
            return Err(Error::Dimension(format!(
                "centers have {} columns, data {d}",
                init.ncols()
            )));
        }
        if k == 0 || n < k {
            return Err(Error::InvalidArgument(format!(
                "{k} clusters for {n} samples"
            )));
        }
        let tol = opts.tol * mean_variance(x);
        let mut centers = init.to_owned();
        let mut history = vec![centers.clone()];
        let mut labels_old = vec![usize::MAX; n];
        let mut labels = vec![0; n];
        let mut strict = false;
        let mut n_iter = 0;
        for it in 0..opts.max_iter.max(1) {
            n_iter = it + 1;
            assign(x, centers.as_ref(), &mut labels);
            let new = update_centers(x, centers.as_ref(), &mut labels);
            let shift: f64 = (0..k)
                .map(|c| sq_dist(new.as_ref(), c, centers.as_ref(), c))
                .sum();
            centers = new;
            history.push(centers.clone());
            if labels == labels_old {
                strict = true;
                break;
            }
            if shift <= tol {
                break;
            }
            labels_old.clone_from(&labels);
        }
        if !strict {
            assign(x, centers.as_ref(), &mut labels);
        }
        let inertia = (0..n)
            .map(|i| sq_dist(x, i, centers.as_ref(), labels[i]))
            .sum();
        Ok(Self {
            centers,
            labels,
            inertia,
            n_iter,
            history,
        })
    }

    /// k-means with k-means++ seeding, keeping the best of `opts.n_init` runs
    /// (lowest inertia).
    ///
    /// # Errors
    ///
    /// If `k` is zero or exceeds the number of rows.
    pub fn fit<R: Rng + ?Sized>(
        x: MatRef<'_>,
        k: usize,
        opts: &KMeansOptions,
        rng: &mut R,
    ) -> Result<Self> {
        let mut best: Option<Self> = None;
        for _ in 0..opts.n_init.max(1) {
            let init = kmeans_plus_plus(x, k, rng)?;
            let run = Self::lloyd(x, init.as_ref(), opts)?;
            if best.as_ref().is_none_or(|b| run.inertia < b.inertia) {
                best = Some(run);
            }
        }
        best.ok_or_else(|| Error::InvalidArgument("no runs".into()))
    }

    /// Nearest center for each row of `x`.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict(&self, x: MatRef<'_>) -> Result<Vec<usize>> {
        crate::check_features(x, self.centers.ncols())?;
        let mut labels = vec![0; x.nrows()];
        assign(x, self.centers.as_ref(), &mut labels);
        Ok(labels)
    }
}

/// Greedy k-means++ seeding (Arthur & Vassilvitskii 2007, with scikit-learn's
/// `2 + ⌊ln k⌋` candidate draws per center, keeping the one that lowers the
/// potential most).
///
/// # Errors
///
/// If `k` is zero or exceeds the number of rows.
pub fn kmeans_plus_plus<R: Rng + ?Sized>(x: MatRef<'_>, k: usize, rng: &mut R) -> Result<Mat> {
    let n = x.nrows();
    if k == 0 || k > n {
        return Err(Error::InvalidArgument(format!(
            "{k} clusters for {n} samples"
        )));
    }
    let trials = 2 + (k as f64).ln().floor() as usize;
    let mut chosen = vec![rng.random_range(0..n)];
    let mut closest: Vec<f64> = (0..n).map(|i| sq_dist(x, i, x, chosen[0])).collect();
    while chosen.len() < k {
        let pot: f64 = closest.iter().sum();
        let mut best: Option<(usize, f64, Vec<f64>)> = None;
        for _ in 0..trials {
            let cand = if pot > 0.0 {
                let r = rng.random::<f64>() * pot;
                let mut acc = 0.0;
                closest
                    .iter()
                    .position(|&c| {
                        acc += c;
                        acc > r
                    })
                    .unwrap_or(n - 1)
            } else {
                rng.random_range(0..n)
            };
            let dist: Vec<f64> = (0..n)
                .map(|i| closest[i].min(sq_dist(x, i, x, cand)))
                .collect();
            let p: f64 = dist.iter().sum();
            if best.as_ref().is_none_or(|b| p < b.1) {
                best = Some((cand, p, dist));
            }
        }
        if let Some((c, _, dist)) = best {
            chosen.push(c);
            closest = dist;
        }
    }
    Ok(Mat::from_fn(k, x.ncols(), |i, j| x[(chosen[i], j)]))
}

/// Average of the per-feature (population) variances.
fn mean_variance(x: MatRef<'_>) -> f64 {
    let n = x.nrows() as f64;
    let d = x.ncols();
    if d == 0 {
        return 0.0;
    }
    (0..d)
        .map(|j| {
            let col = x.col(j);
            let m = col.iter().sum::<f64>() / n;
            col.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n
        })
        .sum::<f64>()
        / d as f64
}

/// Label each row with its nearest center (lowest index on ties).
fn assign(x: MatRef<'_>, centers: MatRef<'_>, labels: &mut [usize]) {
    for (i, l) in labels.iter_mut().enumerate() {
        let mut best = (0, f64::INFINITY);
        for c in 0..centers.nrows() {
            let dd = sq_dist(x, i, centers, c);
            if dd < best.1 {
                best = (c, dd);
            }
        }
        *l = best.0;
    }
}

/// Cluster means. An empty cluster takes the point farthest from its current
/// center (scikit-learn's relocation rule), and that point is relabelled.
fn update_centers(x: MatRef<'_>, centers: MatRef<'_>, labels: &mut [usize]) -> Mat {
    let (k, d) = (centers.nrows(), x.ncols());
    let mut sums = Mat::zeros(k, d);
    let mut counts = vec![0usize; k];
    for (i, &l) in labels.iter().enumerate() {
        counts[l] += 1;
        for j in 0..d {
            sums[(l, j)] += x[(i, j)];
        }
    }
    let empty: Vec<usize> = (0..k).filter(|&c| counts[c] == 0).collect();
    if !empty.is_empty() {
        let mut far: Vec<usize> = (0..labels.len()).collect();
        far.sort_by(|&a, &b| {
            sq_dist(x, b, centers, labels[b]).total_cmp(&sq_dist(x, a, centers, labels[a]))
        });
        for (&c, &i) in empty.iter().zip(&far) {
            let old = labels[i];
            counts[old] -= 1;
            for j in 0..d {
                sums[(old, j)] -= x[(i, j)];
                sums[(c, j)] = x[(i, j)];
            }
            counts[c] = 1;
            labels[i] = c;
        }
    }
    Mat::from_fn(k, d, |c, j| {
        if counts[c] == 0 {
            centers[(c, j)]
        } else {
            sums[(c, j)] / counts[c] as f64
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn blobs() -> Mat {
        // Two well separated groups of four points.
        let pts = [
            [0.0, 0.0],
            [0.1, 0.2],
            [-0.1, 0.1],
            [0.2, -0.1],
            [5.0, 5.0],
            [5.1, 4.9],
            [4.8, 5.2],
            [5.2, 5.1],
        ];
        Mat::from_fn(8, 2, |i, j| pts[i][j])
    }

    #[test]
    fn lloyd_separates_blobs() {
        let x = blobs();
        let init = Mat::from_fn(2, 2, |i, _| if i == 0 { 1.0 } else { 3.0 });
        let km = KMeans::lloyd(x.as_ref(), init.as_ref(), &KMeansOptions::default()).unwrap();
        assert_eq!(km.labels, vec![0, 0, 0, 0, 1, 1, 1, 1]);
        assert!((km.centers[(0, 0)] - 0.05).abs() < 1e-14);
        assert!((km.centers[(1, 1)] - 5.05).abs() < 1e-14);
        // Converges in two iterations: one move, one confirming pass.
        assert_eq!(km.n_iter, 2);
        assert_eq!(km.history.len(), 3);
        let expected: f64 = (0..8)
            .map(|i| sq_dist(x.as_ref(), i, km.centers.as_ref(), km.labels[i]))
            .sum();
        assert!((km.inertia - expected).abs() < 1e-14);
        assert_eq!(
            km.predict(Mat::from_fn(1, 2, |_, _| 4.0).as_ref()).unwrap(),
            vec![1]
        );
    }

    #[test]
    fn plus_plus_finds_both_blobs() {
        let x = blobs();
        let mut rng = StdRng::seed_from_u64(1);
        let opts = KMeansOptions {
            n_init: 3,
            ..KMeansOptions::default()
        };
        let km = KMeans::fit(x.as_ref(), 2, &opts, &mut rng).unwrap();
        assert_ne!(km.labels[0], km.labels[4]);
        assert!(km.labels[..4].iter().all(|&l| l == km.labels[0]));
    }

    #[test]
    fn empty_cluster_is_relocated() {
        let x = blobs();
        // The second center is far from everything and gets no points at first.
        let init = Mat::from_fn(2, 2, |i, _| if i == 0 { 2.5 } else { 100.0 });
        let km = KMeans::lloyd(x.as_ref(), init.as_ref(), &KMeansOptions::default()).unwrap();
        assert!(km.labels.contains(&1));
        assert!(km.centers[(1, 0)] < 10.0);
    }
}
