//! Agglomerative hierarchical clustering and dendrograms (Sec. 5.4, Eqs. 5.14,
//! Codes 5.8–5.9).
//!
//! [`pdist`] computes pairwise distances in SciPy's condensed order, [`linkage`]
//! merges the closest pair of clusters until one is left and returns SciPy's
//! `(n − 1) × 4` linkage matrix `Z` (MATLAB's has three columns and 1-based ids),
//! and [`Dendrogram`] lays the tree out exactly as `scipy.cluster.hierarchy.dendrogram`
//! does, including its leaf order and link colors.
//!
//! The merge distances use SciPy's Lance–Williams updates, so `Z` agrees with
//! `scipy.cluster.hierarchy.linkage` to rounding. Rows are in merge order; for the
//! monotone methods (all but centroid and median) that is increasing distance.
//! The search is the plain `O(n³)` algorithm: fine for the hundreds of points of
//! the book's examples, slow beyond a few thousand.

use crate::small::sq_dist;
use skeg_lab_core::{Error, Mat, MatRef, Result};

/// Distance between observations (Eqs. 5.14a–e).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Metric {
    /// `‖x_j − x_k‖₂`.
    #[default]
    Euclidean,
    /// `‖x_j − x_k‖₂²`.
    SqEuclidean,
    /// Manhattan distance `‖x_j − x_k‖₁`.
    Cityblock,
    /// Maximum distance `‖x_j − x_k‖_∞`.
    Chebyshev,
    /// `√((x_j − x_k)ᵀ C⁻¹ (x_j − x_k))` with `C` the sample covariance of the data
    /// (SciPy's default; Eq. 5.14e omits the square root).
    Mahalanobis,
}

/// How the distance between two clusters is defined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Linkage {
    /// Nearest pair (minimum distance).
    Single,
    /// Farthest pair (maximum distance).
    Complete,
    /// Mean of all pairwise distances (UPGMA); the book's choice.
    #[default]
    Average,
    /// Mean of the distances to the two merged halves (WPGMA).
    Weighted,
    /// Distance between centroids (Euclidean input only).
    Centroid,
    /// Distance between the midpoints of merged clusters (WPGMC; Euclidean only).
    /// This is the "merged into a single new point midway between" rule of Fig. 5.13.
    Median,
    /// Ward's minimum-variance criterion (Euclidean input only).
    Ward,
}

/// Pairwise distances between the rows of `x` in SciPy's condensed order
/// `(0,1), (0,2), …, (0,n−1), (1,2), …`, length `n (n − 1) / 2`.
///
/// # Errors
///
/// For [`Metric::Mahalanobis`] when the sample covariance is singular.
pub fn pdist(x: MatRef<'_>, metric: Metric) -> Result<Vec<f64>> {
    let n = x.nrows();
    let d = x.ncols();
    let vi = if metric == Metric::Mahalanobis {
        Some(inverse_covariance(x)?)
    } else {
        None
    };
    let mut out = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    let mut diff = vec![0.0; d];
    for i in 0..n {
        for j in i + 1..n {
            for (k, dk) in diff.iter_mut().enumerate() {
                *dk = x[(i, k)] - x[(j, k)];
            }
            let v = match metric {
                Metric::Euclidean => sq_dist(x, i, x, j).sqrt(),
                Metric::SqEuclidean => sq_dist(x, i, x, j),
                Metric::Cityblock => diff.iter().map(|v| v.abs()).sum(),
                Metric::Chebyshev => diff.iter().fold(0.0_f64, |m, v| m.max(v.abs())),
                Metric::Mahalanobis => {
                    let vi = vi.as_ref().map_or_else(|| unreachable!(), Mat::as_ref);
                    let mut q = 0.0;
                    for a in 0..d {
                        for b in 0..d {
                            q += diff[a] * vi[(a, b)] * diff[b];
                        }
                    }
                    q.max(0.0).sqrt()
                }
            };
            out.push(v);
        }
    }
    Ok(out)
}

/// Inverse of the unbiased sample covariance of the rows of `x`.
fn inverse_covariance(x: MatRef<'_>) -> Result<Mat> {
    let (n, d) = (x.nrows(), x.ncols());
    if n < 2 {
        return Err(Error::InvalidArgument("need two samples".into()));
    }
    let idx: Vec<usize> = (0..n).collect();
    let m = crate::small::mean_rows(x, &idx);
    let c = Mat::from_fn(d, d, |a, b| {
        (0..n)
            .map(|i| (x[(i, a)] - m[a]) * (x[(i, b)] - m[b]))
            .sum::<f64>()
            / (n - 1) as f64
    });
    let l = crate::small::cholesky(c.as_ref())?;
    let mut inv = Mat::zeros(d, d);
    for col in 0..d {
        let e: Vec<f64> = (0..d).map(|i| f64::from(u8::from(i == col))).collect();
        let z = crate::small::forward_sub(l.as_ref(), &e);
        // Back substitution with Lᵀ.
        let mut y = vec![0.0; d];
        for i in (0..d).rev() {
            let s: f64 = (i + 1..d).map(|k| l[(k, i)] * y[k]).sum();
            y[i] = (z[i] - s) / l[(i, i)];
        }
        for i in 0..d {
            inv[(i, col)] = y[i];
        }
    }
    Ok(inv)
}

/// Number of observations `n` for a condensed distance vector of length
/// `n (n − 1) / 2`.
fn condensed_size(len: usize) -> Result<usize> {
    let n = f64::midpoint(1.0, (1.0 + 8.0 * len as f64).sqrt()).round() as usize;
    if n * (n - 1) / 2 == len && n >= 2 {
        Ok(n)
    } else {
        Err(Error::Dimension(format!(
            "{len} is not n(n−1)/2 for any n ≥ 2"
        )))
    }
}

/// Agglomerative clustering of the condensed distances `y` (from [`pdist`]).
///
/// Returns SciPy's linkage matrix `Z`, `(n − 1) × 4`: row `t` merges clusters
/// `Z[t,0] < Z[t,1]` at distance `Z[t,2]` into cluster `n + t`, holding `Z[t,3]`
/// observations. Observations are clusters `0 … n−1`.
///
/// Centroid, median and Ward are defined for Euclidean distances.
///
/// # Errors
///
/// If `y` is not a condensed distance vector.
pub fn linkage(y: &[f64], method: Linkage) -> Result<Mat> {
    let n = condensed_size(y.len())?;
    // Full symmetric matrix indexed by slot; a merged cluster takes the slot of its
    // lower-slot member.
    let mut d = vec![0.0; n * n];
    let mut k = 0;
    for i in 0..n {
        for j in i + 1..n {
            d[i * n + j] = y[k];
            d[j * n + i] = y[k];
            k += 1;
        }
    }
    let mut active = vec![true; n];
    let mut id: Vec<usize> = (0..n).collect();
    let mut size = vec![1usize; n];
    let mut z = Mat::zeros(n - 1, 4);
    for step in 0..n - 1 {
        let mut best = (0, 0, f64::INFINITY);
        for i in 0..n {
            if !active[i] {
                continue;
            }
            for j in i + 1..n {
                if active[j] && d[i * n + j] < best.2 {
                    best = (i, j, d[i * n + j]);
                }
            }
        }
        let (x, yy, dxy) = best;
        let (sx, sy) = (size[x] as f64, size[yy] as f64);
        for i in 0..n {
            if !active[i] || i == x || i == yy {
                continue;
            }
            let (dxi, dyi) = (d[x * n + i], d[yy * n + i]);
            let si = size[i] as f64;
            let v = match method {
                Linkage::Single => dxi.min(dyi),
                Linkage::Complete => dxi.max(dyi),
                Linkage::Average => (sx * dxi + sy * dyi) / (sx + sy),
                Linkage::Weighted => 0.5 * (dxi + dyi),
                Linkage::Centroid => ((((sx * dxi * dxi) + (sy * dyi * dyi))
                    - (sx * sy * dxy * dxy) / (sx + sy))
                    / (sx + sy))
                    .max(0.0)
                    .sqrt(),
                Linkage::Median => (0.5 * (dxi * dxi + dyi * dyi) - 0.25 * dxy * dxy)
                    .max(0.0)
                    .sqrt(),
                Linkage::Ward => {
                    let t = 1.0 / (sx + sy + si);
                    ((si + sx) * t * dxi * dxi + (si + sy) * t * dyi * dyi - si * t * dxy * dxy)
                        .max(0.0)
                        .sqrt()
                }
            };
            d[x * n + i] = v;
            d[i * n + x] = v;
        }
        let (a, b) = (id[x].min(id[yy]), id[x].max(id[yy]));
        z[(step, 0)] = a as f64;
        z[(step, 1)] = b as f64;
        z[(step, 2)] = dxy;
        z[(step, 3)] = (size[x] + size[yy]) as f64;
        active[yy] = false;
        size[x] += size[yy];
        id[x] = n + step;
    }
    Ok(z)
}

/// Check that `z` looks like a linkage matrix and return the number of observations.
fn check_linkage(z: MatRef<'_>) -> Result<usize> {
    if z.ncols() != 4 || z.nrows() == 0 {
        return Err(Error::Dimension(format!(
            "linkage matrix must be (n−1) × 4, got {} × {}",
            z.nrows(),
            z.ncols()
        )));
    }
    let n = z.nrows() + 1;
    for t in 0..z.nrows() {
        for c in 0..2 {
            let v = z[(t, c)];
            if v < 0.0 || v >= (n + t) as f64 || v.fract() != 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "row {t} refers to cluster {v}, not formed yet"
                )));
            }
        }
    }
    Ok(n)
}

/// Flat clusters from cutting the tree at height `t` (SciPy's
/// `fcluster(Z, t, criterion='distance')`, numbered from 0 instead of 1): two
/// observations share a cluster when they are joined at a distance `≤ t`. Clusters
/// are numbered in dendrogram order from the left.
///
/// # Errors
///
/// If `z` is not a linkage matrix.
pub fn fcluster_distance(z: MatRef<'_>, t: f64) -> Result<Vec<usize>> {
    let n = check_linkage(z)?;
    let mut labels = vec![0; n];
    let mut next = 0;
    // Pre-order walk from the root; the first node at or below t claims its leaves.
    let mut stack = vec![2 * n - 2];
    while let Some(c) = stack.pop() {
        if c < n || z[(c - n, 2)] <= t {
            for leaf in leaves_under(z, n, c) {
                labels[leaf] = next;
            }
            next += 1;
        } else {
            stack.push(z[(c - n, 1)] as usize);
            stack.push(z[(c - n, 0)] as usize);
        }
    }
    Ok(labels)
}

/// Observations below cluster `c`, left to right.
fn leaves_under(z: MatRef<'_>, n: usize, c: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut stack = vec![c];
    while let Some(c) = stack.pop() {
        if c < n {
            out.push(c);
        } else {
            stack.push(z[(c - n, 1)] as usize);
            stack.push(z[(c - n, 0)] as usize);
        }
    }
    out
}

/// Dendrogram layout identical to `scipy.cluster.hierarchy.dendrogram(Z,
/// color_threshold=t)` with no truncation and no sorting: the left child of each
/// merge is `Z[t,0]`, leaves sit at `x = 5, 15, 25, …`, and each merge is drawn as a
/// `⊓` from `(icoord[0], dcoord[0])` up to height `dcoord[1]` and down to
/// `(icoord[3], dcoord[3])`. Links are listed in SciPy's order (post-order).
#[derive(Clone, Debug, PartialEq)]
pub struct Dendrogram {
    /// Observation index at each leaf position, left to right (MATLAB's third
    /// output `O` of `dendrogram`, 0-based; SciPy's `leaves`).
    pub leaves: Vec<usize>,
    /// `x` coordinates of the four corners of each link.
    pub icoord: Vec<[f64; 4]>,
    /// Heights of the four corners of each link.
    pub dcoord: Vec<[f64; 4]>,
    /// Color group of each link: `Some(c)` for links below the color threshold,
    /// one group per subtree (SciPy cycles `C1 … C9`, i.e. `c % 9`), and `None`
    /// for links at or above it (SciPy's `C0`).
    pub colors: Vec<Option<usize>>,
}

impl Dendrogram {
    /// Lay out the tree `z` with link colors split at `color_threshold`
    /// (`0.7 · max(Z[:,2])` is SciPy's default; the book uses `0.85 · max`).
    ///
    /// # Errors
    ///
    /// If `z` is not a linkage matrix.
    pub fn new(z: MatRef<'_>, color_threshold: f64) -> Result<Self> {
        let n = check_linkage(z)?;
        let mut st = Layout {
            z,
            n,
            threshold: color_threshold,
            color: 0,
            below: false,
            out: Self {
                leaves: Vec::with_capacity(n),
                icoord: Vec::with_capacity(n - 1),
                dcoord: Vec::with_capacity(n - 1),
                colors: Vec::with_capacity(n - 1),
            },
        };
        st.visit(2 * n - 2, 0.0);
        Ok(st.out)
    }

    /// Number of distinct color groups (clusters below the threshold that contain
    /// at least one link).
    pub fn n_color_groups(&self) -> usize {
        let mut seen: Vec<usize> = self.colors.iter().flatten().copied().collect();
        seen.sort_unstable();
        seen.dedup();
        seen.len()
    }
}

/// Recursion state of [`Dendrogram::new`], mirroring SciPy's
/// `_dendrogram_calculate_info`.
struct Layout<'a> {
    z: MatRef<'a>,
    n: usize,
    threshold: f64,
    color: usize,
    below: bool,
    out: Dendrogram,
}

impl Layout<'_> {
    /// Lay out cluster `i` starting at `x = iv`; returns (center x, width, height).
    fn visit(&mut self, i: usize, iv: f64) -> (f64, f64, f64) {
        if i < self.n {
            self.out.leaves.push(i);
            return (iv + 5.0, 10.0, 0.0);
        }
        let row = i - self.n;
        let (ua, ub) = (self.z[(row, 0)] as usize, self.z[(row, 1)] as usize);
        let (xa, wa, ha) = self.visit(ua, iv);
        let h = self.z[(row, 2)];
        let c = if h >= self.threshold || self.threshold <= 0.0 {
            if self.below {
                self.color += 1;
            }
            self.below = false;
            None
        } else {
            self.below = true;
            Some(self.color)
        };
        let (xb, wb, hb) = self.visit(ub, iv + wa);
        self.out.icoord.push([xa, xa, xb, xb]);
        self.out.dcoord.push([ha, h, h, hb]);
        self.out.colors.push(c);
        (f64::midpoint(xa, xb), wa + wb, h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn line_points() -> Mat {
        // 1-D points 0, 1, 3, 7 as a 4 × 1 matrix.
        Mat::from_fn(4, 1, |i, _| [0.0, 1.0, 3.0, 7.0][i])
    }

    #[test]
    fn pdist_condensed_order() {
        let x = Mat::from_fn(3, 2, |i, j| [[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]][i][j]);
        let d = pdist(x.as_ref(), Metric::Euclidean).unwrap();
        assert_relative_eq!(d[0], 5.0);
        assert_relative_eq!(d[1], 2f64.sqrt());
        assert_relative_eq!(d[2], 13f64.sqrt());
        let c = pdist(x.as_ref(), Metric::Cityblock).unwrap();
        assert_relative_eq!(c[0], 7.0);
        let m = pdist(x.as_ref(), Metric::Chebyshev).unwrap();
        assert_relative_eq!(m[2], 3.0);
        let s = pdist(x.as_ref(), Metric::SqEuclidean).unwrap();
        assert_relative_eq!(s[0], 25.0);
    }

    #[test]
    fn mahalanobis_is_whitened_euclidean() {
        // With identity-like covariance after scaling, Mahalanobis = Euclidean / σ.
        let x = Mat::from_fn(4, 1, |i, _| [0.0, 1.0, 2.0, 3.0][i]);
        let var: f64 = 5.0 / 3.0; // sample variance of 0..3
        let d = pdist(x.as_ref(), Metric::Mahalanobis).unwrap();
        assert_relative_eq!(d[0], 1.0 / var.sqrt(), epsilon = 1e-14);
    }

    #[expect(
        clippy::float_cmp,
        reason = "merge ids, sizes and distances between small integers are exact"
    )]
    #[test]
    fn linkage_by_hand() {
        let y = pdist(line_points().as_ref(), Metric::Euclidean).unwrap();
        let z = linkage(&y, Linkage::Average).unwrap();
        // {0,1} at 1; {0,1}+{3}: (3 + 2)/2 = 2.5; then +{7}: (7 + 6 + 4)/3.
        assert_eq!(
            [z[(0, 0)], z[(0, 1)], z[(0, 2)], z[(0, 3)]],
            [0.0, 1.0, 1.0, 2.0]
        );
        assert_eq!([z[(1, 0)], z[(1, 1)], z[(1, 3)]], [2.0, 4.0, 3.0]);
        assert_relative_eq!(z[(1, 2)], 2.5);
        assert_eq!([z[(2, 0)], z[(2, 1)]], [3.0, 5.0]);
        assert_relative_eq!(z[(2, 2)], 17.0 / 3.0);
        let single = linkage(&y, Linkage::Single).unwrap();
        assert_relative_eq!(single[(2, 2)], 4.0);
        let complete = linkage(&y, Linkage::Complete).unwrap();
        assert_relative_eq!(complete[(2, 2)], 7.0);
        // Centroid: {0,1} at 0.5, then {0,1,3} centroid 4/3, distance to 7.
        let centroid = linkage(&y, Linkage::Centroid).unwrap();
        assert_relative_eq!(centroid[(1, 2)], 2.5, epsilon = 1e-14);
        assert_relative_eq!(centroid[(2, 2)], 7.0 - 4.0 / 3.0, epsilon = 1e-14);
        // Ward: merging {0,1,3} (mean 4/3) with {7}: sqrt(2·3·1/4) · |7 − 4/3|.
        let ward = linkage(&y, Linkage::Ward).unwrap();
        assert_relative_eq!(
            ward[(2, 2)],
            (2.0 * 3.0 / 4.0f64).sqrt() * (7.0 - 4.0 / 3.0),
            epsilon = 1e-13
        );
    }

    #[expect(clippy::float_cmp, reason = "layout coordinates are exact halves")]
    #[test]
    fn dendrogram_layout_and_clusters() {
        let y = pdist(line_points().as_ref(), Metric::Euclidean).unwrap();
        let z = linkage(&y, Linkage::Average).unwrap();
        let dn = Dendrogram::new(z.as_ref(), 3.0).unwrap();
        assert_eq!(dn.leaves, vec![3, 2, 0, 1]);
        // Post-order: {0,1}, then {2,{0,1}}, then the root.
        assert_eq!(dn.icoord[0], [25.0, 25.0, 35.0, 35.0]);
        assert_eq!(dn.icoord[1], [15.0, 15.0, 30.0, 30.0]);
        assert_eq!(dn.icoord[2], [5.0, 5.0, 22.5, 22.5]);
        assert_eq!(dn.dcoord[1], [0.0, 2.5, 2.5, 1.0]);
        assert_eq!(dn.colors, vec![Some(0), Some(0), None]);
        assert_eq!(dn.n_color_groups(), 1);
        assert_eq!(
            fcluster_distance(z.as_ref(), 3.0).unwrap(),
            vec![1, 1, 1, 0]
        );
        assert_eq!(
            fcluster_distance(z.as_ref(), 0.5).unwrap(),
            vec![2, 3, 1, 0]
        );
    }

    #[test]
    fn rejects_bad_input() {
        assert!(linkage(&[1.0, 2.0], Linkage::Single).is_err());
        assert!(Dendrogram::new(Mat::zeros(2, 3).as_ref(), 1.0).is_err());
    }
}
