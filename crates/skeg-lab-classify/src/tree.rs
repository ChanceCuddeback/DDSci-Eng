//! Classification trees (CART) and random forests (Sec. 5.8, Codes 5.15–5.17).
//!
//! [`DecisionTree`] grows a binary tree top-down: at each node it scans every
//! feature for the threshold that most reduces the Gini impurity
//! `1 − Σ_k p_k²` of the two children, splits, and recurses. The split search is
//! scikit-learn's `DecisionTreeClassifier(splitter="best")`: thresholds halfway
//! between consecutive distinct values, `x ≤ t` goes left, the first strictly best
//! split wins. scikit-learn visits the features in a random order, so it breaks exact
//! ties between features at random; here the lowest feature index wins. Without
//! such ties the trees are identical.
//!
//! Growth stops at `max_depth`, at pure nodes, or below `min_samples_split`.
//! Alternatively `max_splits` grows best-first, always splitting the leaf with the
//! largest impurity decrease, until that many splits are made (scikit-learn's
//! `max_leaf_nodes = max_splits + 1`; MATLAB's `MaxNumSplits` caps the same count
//! but grows level by level, so the two can pick different splits).
//!
//! [`RandomForest`] (Breiman 2001) averages the class probabilities of trees grown
//! on bootstrap resamples, each split choosing among a random subset of features.

use std::collections::BinaryHeap;
use std::fmt::Write as _;

use rand::seq::SliceRandom;
use rand::{Rng, RngExt};

use crate::metrics::select_rows;
use skeg_lab_core::{Error, Mat, MatRef, Result};

/// Values closer than this count as equal when scanning thresholds (scikit-learn's
/// `FEATURE_THRESHOLD`).
const FEATURE_THRESHOLD: f64 = 1e-7;

/// Growth limits (defaults grow a full tree, like scikit-learn).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeOptions {
    /// Maximum depth (root at depth 0); `None` for unlimited.
    pub max_depth: Option<usize>,
    /// Maximum number of splits, grown best-first; `None` grows depth-first.
    pub max_splits: Option<usize>,
    /// Nodes with fewer samples are not split (2).
    pub min_samples_split: usize,
    /// Each child must keep at least this many samples (1).
    pub min_samples_leaf: usize,
    /// Features drawn at random per split; `None` uses all of them, in order.
    pub max_features: Option<usize>,
}

impl Default for TreeOptions {
    fn default() -> Self {
        Self {
            max_depth: None,
            max_splits: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: None,
        }
    }
}

/// One node of a [`DecisionTree`].
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// Split feature (unused for leaves).
    pub feature: usize,
    /// Rows with `x[feature] ≤ threshold` go to `left`.
    pub threshold: f64,
    /// Children `(left, right)`, or `None` for a leaf.
    pub children: Option<(usize, usize)>,
    /// Training samples reaching the node.
    pub n_samples: usize,
    /// Gini impurity of those samples.
    pub impurity: f64,
    /// Class counts of those samples.
    pub counts: Vec<f64>,
}

/// A fitted classification tree. Nodes are numbered in depth-first pre-order
/// (left before right), like scikit-learn's `tree_` arrays, when grown
/// depth-first; in order of creation when grown best-first.
#[derive(Clone, Debug)]
pub struct DecisionTree {
    /// The nodes; `nodes[0]` is the root.
    pub nodes: Vec<Node>,
    /// Number of features seen in training.
    pub n_features: usize,
    /// Number of classes seen in training.
    pub n_classes: usize,
}

/// Best split found at a node.
struct Split {
    feature: usize,
    threshold: f64,
    /// Number of samples going left (position in the node's sorted sample range).
    pos: usize,
    imp_left: f64,
    imp_right: f64,
}

/// Gini impurity from class counts.
fn gini(counts: &[f64], n: f64) -> f64 {
    let sq: f64 = counts.iter().map(|c| c * c).sum();
    1.0 - sq / (n * n)
}

/// Builder state shared by the depth-first and best-first growers.
struct Builder<'a, R: ?Sized> {
    x: MatRef<'a>,
    y: &'a [usize],
    k: usize,
    opts: TreeOptions,
    rng: Option<&'a mut R>,
    samples: Vec<usize>,
    nodes: Vec<Node>,
}

impl<R: Rng + ?Sized> Builder<'_, R> {
    fn counts(&self, start: usize, end: usize) -> Vec<f64> {
        let mut c = vec![0.0; self.k];
        for &i in &self.samples[start..end] {
            c[self.y[i]] += 1.0;
        }
        c
    }

    /// Feature visiting order: all features in order, or a random permutation of
    /// which the first `max_features` non-constant ones are searched.
    fn feature_order(&mut self) -> Vec<usize> {
        let d = self.x.ncols();
        let mut order: Vec<usize> = (0..d).collect();
        if let (Some(_), Some(rng)) = (self.opts.max_features, self.rng.as_deref_mut()) {
            order.shuffle(rng);
        }
        order
    }

    /// Best split of `samples[start..end]`, reordering that range so the left child
    /// comes first. `None` if no valid split exists.
    fn best_split(&mut self, start: usize, end: usize) -> Option<Split> {
        let n = end - start;
        let nf = n as f64;
        let msl = self.opts.min_samples_leaf.max(1);
        let total = self.counts(start, end);
        let limit = self.opts.max_features.unwrap_or(usize::MAX);
        let mut best: Option<(f64, Split)> = None;
        let mut best_order: Vec<usize> = Vec::new();
        let mut visited = 0;
        let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(n);
        for f in self.feature_order() {
            if visited >= limit {
                break;
            }
            pairs.clear();
            pairs.extend(
                self.samples[start..end]
                    .iter()
                    .map(|&i| (self.x[(i, f)], i)),
            );
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            if pairs[n - 1].0 <= pairs[0].0 + FEATURE_THRESHOLD {
                continue; // constant feature
            }
            visited += 1;
            let mut left = vec![0.0; self.k];
            let mut p = 0;
            let mut found_here = false;
            while p < n {
                while p + 1 < n && pairs[p + 1].0 <= pairs[p].0 + FEATURE_THRESHOLD {
                    left[self.y[pairs[p].1]] += 1.0;
                    p += 1;
                }
                left[self.y[pairs[p].1]] += 1.0;
                p += 1;
                if p >= n || p < msl || n - p < msl {
                    continue;
                }
                let (nl, nr) = (p as f64, nf - p as f64);
                let right: Vec<f64> = total.iter().zip(&left).map(|(t, l)| t - l).collect();
                let (gl, gr) = (gini(&left, nl), gini(&right, nr));
                let proxy = -nr * gr - nl * gl;
                if best.as_ref().is_none_or(|b| proxy > b.0) {
                    let (a, b) = (pairs[p - 1].0, pairs[p].0);
                    let mut t = a / 2.0 + b / 2.0;
                    #[expect(clippy::float_cmp, reason = "scikit-learn's exact rounding guard")]
                    if t == b || t.is_infinite() {
                        t = a;
                    }
                    best = Some((
                        proxy,
                        Split {
                            feature: f,
                            threshold: t,
                            pos: p,
                            imp_left: gl,
                            imp_right: gr,
                        },
                    ));
                    found_here = true;
                }
            }
            if found_here {
                best_order = pairs.iter().map(|&(_, i)| i).collect();
            }
        }
        let (_, split) = best?;
        self.samples[start..end].copy_from_slice(&best_order);
        Some(split)
    }

    fn push_node(&mut self, start: usize, end: usize, impurity: f64) -> usize {
        let counts = self.counts(start, end);
        self.nodes.push(Node {
            feature: 0,
            threshold: f64::NAN,
            children: None,
            n_samples: end - start,
            impurity,
            counts,
        });
        self.nodes.len() - 1
    }

    fn may_split(&self, n: usize, depth: usize, impurity: f64) -> bool {
        let o = self.opts;
        !(o.max_depth.is_some_and(|m| depth >= m)
            || n < o.min_samples_split
            || n < 2 * o.min_samples_leaf
            || impurity <= f64::EPSILON)
    }

    /// Depth-first growth in pre-order, like scikit-learn's `DepthFirstTreeBuilder`.
    fn grow_depth_first(&mut self) {
        let n = self.samples.len();
        let root_imp = gini(&self.counts(0, n), n as f64);
        // (start, end, depth, impurity, parent slot to fill)
        let mut stack = vec![(0, n, 0usize, root_imp, None::<(usize, bool)>)];
        while let Some((start, end, depth, imp, parent)) = stack.pop() {
            let id = self.push_node(start, end, imp);
            if let Some((p, is_left)) = parent {
                let ch = self.nodes[p].children.get_or_insert((0, 0));
                if is_left {
                    ch.0 = id;
                } else {
                    ch.1 = id;
                }
            }
            if !self.may_split(end - start, depth, imp) {
                continue;
            }
            let Some(s) = self.best_split(start, end) else {
                continue;
            };
            self.nodes[id].feature = s.feature;
            self.nodes[id].threshold = s.threshold;
            self.nodes[id].children = Some((0, 0));
            let mid = start + s.pos;
            stack.push((mid, end, depth + 1, s.imp_right, Some((id, false))));
            stack.push((start, mid, depth + 1, s.imp_left, Some((id, true))));
        }
    }

    /// Best-first growth with at most `max_splits` splits.
    fn grow_best_first(&mut self, max_splits: usize) {
        #[derive(PartialEq)]
        struct Cand {
            gain: f64,
            id: usize,
            start: usize,
            end: usize,
            depth: usize,
        }
        impl Eq for Cand {}
        impl PartialOrd for Cand {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Cand {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                // Larger gain first; earlier node first on ties.
                self.gain.total_cmp(&o.gain).then(o.id.cmp(&self.id))
            }
        }
        let n_total = self.samples.len() as f64;
        let mut heap = BinaryHeap::new();
        let n = self.samples.len();
        let root_imp = gini(&self.counts(0, n), n as f64);
        let root = self.push_node(0, n, root_imp);
        let consider = |b: &mut Self,
                        heap: &mut BinaryHeap<Cand>,
                        id: usize,
                        start: usize,
                        end: usize,
                        depth: usize| {
            let imp = b.nodes[id].impurity;
            if !b.may_split(end - start, depth, imp) {
                return;
            }
            if let Some(s) = b.best_split(start, end) {
                let nn = (end - start) as f64;
                let (nl, nr) = (s.pos as f64, nn - s.pos as f64);
                let gain = nn / n_total * (imp - nl / nn * s.imp_left - nr / nn * s.imp_right);
                heap.push(Cand {
                    gain,
                    id,
                    start,
                    end,
                    depth,
                });
            }
        };
        consider(self, &mut heap, root, 0, n, 0);
        let mut splits = 0;
        while splits < max_splits {
            let Some(c) = heap.pop() else { break };
            // Re-run the search: other splits may have reordered this range.
            let Some(s) = self.best_split(c.start, c.end) else {
                continue;
            };
            let mid = c.start + s.pos;
            let l = self.push_node(c.start, mid, s.imp_left);
            let r = self.push_node(mid, c.end, s.imp_right);
            let node = &mut self.nodes[c.id];
            node.feature = s.feature;
            node.threshold = s.threshold;
            node.children = Some((l, r));
            splits += 1;
            consider(self, &mut heap, l, c.start, mid, c.depth + 1);
            consider(self, &mut heap, r, mid, c.end, c.depth + 1);
        }
    }
}

impl DecisionTree {
    /// Grow a tree on rows `x` with class indices `labels`.
    ///
    /// # Errors
    ///
    /// On mismatched shapes or empty data.
    pub fn fit(x: MatRef<'_>, labels: &[usize], opts: &TreeOptions) -> Result<Self> {
        Self::fit_inner::<rand::rngs::StdRng>(x, labels, opts, None)
    }

    /// Like [`DecisionTree::fit`], drawing `opts.max_features` random features per
    /// split from `rng` (as in a random forest).
    ///
    /// # Errors
    ///
    /// On mismatched shapes or empty data.
    pub fn fit_random<R: Rng + ?Sized>(
        x: MatRef<'_>,
        labels: &[usize],
        opts: &TreeOptions,
        rng: &mut R,
    ) -> Result<Self> {
        Self::fit_inner(x, labels, opts, Some(rng))
    }

    fn fit_inner<R: Rng + ?Sized>(
        x: MatRef<'_>,
        labels: &[usize],
        opts: &TreeOptions,
        rng: Option<&mut R>,
    ) -> Result<Self> {
        crate::check_xy(x, labels)?;
        let k = crate::n_classes(labels);
        let mut b = Builder {
            x,
            y: labels,
            k,
            opts: *opts,
            rng,
            samples: (0..x.nrows()).collect(),
            nodes: Vec::new(),
        };
        match opts.max_splits {
            Some(m) => b.grow_best_first(m),
            None => b.grow_depth_first(),
        }
        Ok(Self {
            nodes: b.nodes,
            n_features: x.ncols(),
            n_classes: k,
        })
    }

    /// Index of the leaf reached by row `i` of `x`.
    fn leaf(&self, x: MatRef<'_>, i: usize) -> usize {
        let mut id = 0;
        while let Some((l, r)) = self.nodes[id].children {
            let nd = &self.nodes[id];
            id = if x[(i, nd.feature)] <= nd.threshold {
                l
            } else {
                r
            };
        }
        id
    }

    /// Leaf index for each row (scikit-learn's `apply`).
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn apply(&self, x: MatRef<'_>) -> Result<Vec<usize>> {
        crate::check_features(x, self.n_features)?;
        Ok((0..x.nrows()).map(|i| self.leaf(x, i)).collect())
    }

    /// Class probabilities (leaf class fractions), `n × n_classes`.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict_proba(&self, x: MatRef<'_>) -> Result<Mat> {
        let leaves = self.apply(x)?;
        Ok(Mat::from_fn(x.nrows(), self.n_classes, |i, c| {
            let nd = &self.nodes[leaves[i]];
            nd.counts[c] / nd.n_samples as f64
        }))
    }

    /// Majority class of the leaf reached by each row.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict(&self, x: MatRef<'_>) -> Result<Vec<usize>> {
        let leaves = self.apply(x)?;
        Ok(leaves
            .iter()
            .map(|&l| crate::argmax(self.nodes[l].counts.iter().copied()))
            .collect())
    }

    /// Number of splits (internal nodes).
    pub fn n_splits(&self) -> usize {
        self.nodes.iter().filter(|n| n.children.is_some()).count()
    }

    /// Depth of the deepest leaf (a lone root has depth 0).
    pub fn depth(&self) -> usize {
        let mut best = 0;
        let mut stack = vec![(0usize, 0usize)];
        while let Some((id, d)) = stack.pop() {
            best = best.max(d);
            if let Some((l, r)) = self.nodes[id].children {
                stack.push((l, d + 1));
                stack.push((r, d + 1));
            }
        }
        best
    }

    /// Mean decrease in impurity per feature, normalized to sum to one
    /// (scikit-learn's `feature_importances_`): each split credits its feature with
    /// `n_node · G_node − n_left · G_left − n_right · G_right`.
    pub fn feature_importances(&self) -> Vec<f64> {
        let mut imp = vec![0.0; self.n_features];
        for nd in &self.nodes {
            if let Some((l, r)) = nd.children {
                let (a, b) = (&self.nodes[l], &self.nodes[r]);
                imp[nd.feature] += nd.n_samples as f64 * nd.impurity
                    - a.n_samples as f64 * a.impurity
                    - b.n_samples as f64 * b.impurity;
            }
        }
        let total: f64 = imp.iter().sum();
        if total > 0.0 {
            for v in &mut imp {
                *v /= total;
            }
        }
        imp
    }

    /// Text rendering, one node per line, indented by depth (like Figs. 5.25–5.26
    /// or scikit-learn's `export_text`). `features` and `classes` name the columns
    /// and classes; missing names print as `x1, x2, …` (1-based, as in the book) and
    /// class indices.
    pub fn to_text(&self, features: &[&str], classes: &[&str]) -> String {
        let fname = |f: usize| {
            features
                .get(f)
                .map_or_else(|| format!("x{}", f + 1), |s| (*s).to_string())
        };
        let cname = |c: usize| {
            classes
                .get(c)
                .map_or_else(|| c.to_string(), |s| (*s).to_string())
        };
        let mut out = String::new();
        let mut stack = vec![(0usize, 0usize, String::new())];
        while let Some((id, depth, prefix)) = stack.pop() {
            let nd = &self.nodes[id];
            let pad = "|   ".repeat(depth);
            // Writing to a `String` cannot fail.
            if let Some((l, r)) = nd.children {
                let f = fname(nd.feature);
                let _ = writeln!(
                    out,
                    "{pad}{prefix}{f} < {:.6} (n = {})",
                    nd.threshold, nd.n_samples
                );
                stack.push((r, depth + 1, format!("{f} >= {:.6}: ", nd.threshold)));
                stack.push((l, depth + 1, format!("{f} < {:.6}: ", nd.threshold)));
            } else {
                let c = crate::argmax(nd.counts.iter().copied());
                let _ = writeln!(
                    out,
                    "{pad}{prefix}class {} (n = {}, counts {:?})",
                    cname(c),
                    nd.n_samples,
                    nd.counts
                );
            }
        }
        out
    }
}

/// A random forest of classification trees.
#[derive(Clone, Debug)]
pub struct RandomForest {
    /// The trees.
    pub trees: Vec<DecisionTree>,
    /// Number of classes seen in training.
    pub n_classes: usize,
}

impl RandomForest {
    /// Grow `n_trees` trees, each on a bootstrap resample of the rows, drawing
    /// `opts.max_features` features per split (scikit-learn's default for
    /// classification is `⌊√d⌋`, used when `opts.max_features` is `None`).
    ///
    /// # Errors
    ///
    /// On mismatched shapes, empty data or `n_trees = 0`.
    pub fn fit<R: Rng + ?Sized>(
        x: MatRef<'_>,
        labels: &[usize],
        n_trees: usize,
        opts: &TreeOptions,
        rng: &mut R,
    ) -> Result<Self> {
        crate::check_xy(x, labels)?;
        if n_trees == 0 {
            return Err(Error::InvalidArgument("need at least one tree".into()));
        }
        let n = x.nrows();
        let d = x.ncols();
        let opts = TreeOptions {
            max_features: Some(
                opts.max_features
                    .unwrap_or_else(|| ((d as f64).sqrt() as usize).max(1)),
            ),
            ..*opts
        };
        let k = crate::n_classes(labels);
        let mut trees = Vec::with_capacity(n_trees);
        for _ in 0..n_trees {
            let idx: Vec<usize> = (0..n).map(|_| rng.random_range(0..n)).collect();
            let xb = select_rows(x, &idx);
            let yb: Vec<usize> = idx.iter().map(|&i| labels[i]).collect();
            let mut t = DecisionTree::fit_random(xb.as_ref(), &yb, &opts, rng)?;
            // A resample can miss the top class; pad the counts to all classes.
            t.n_classes = k;
            for nd in &mut t.nodes {
                nd.counts.resize(k, 0.0);
            }
            trees.push(t);
        }
        Ok(Self {
            trees,
            n_classes: k,
        })
    }

    /// Mean of the trees' class probabilities, `n × n_classes`.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict_proba(&self, x: MatRef<'_>) -> Result<Mat> {
        let mut p = Mat::zeros(x.nrows(), self.n_classes);
        for t in &self.trees {
            p += t.predict_proba(x)?;
        }
        let m = self.trees.len() as f64;
        Ok(Mat::from_fn(p.nrows(), p.ncols(), |i, j| p[(i, j)] / m))
    }

    /// Class with the highest mean probability for each row.
    ///
    /// # Errors
    ///
    /// If `x` has the wrong number of columns.
    pub fn predict(&self, x: MatRef<'_>) -> Result<Vec<usize>> {
        let p = self.predict_proba(x)?;
        Ok((0..p.nrows())
            .map(|i| crate::argmax((0..p.ncols()).map(|c| p[(i, c)])))
            .collect())
    }

    /// Mean of the trees' normalized feature importances, over the trees that
    /// split at least once, renormalized to sum to one (scikit-learn's rule).
    pub fn feature_importances(&self) -> Vec<f64> {
        let d = self.trees.first().map_or(0, |t| t.n_features);
        let mut imp = vec![0.0; d];
        for t in self.trees.iter().filter(|t| t.n_splits() > 0) {
            for (a, b) in imp.iter_mut().zip(t.feature_importances()) {
                *a += b;
            }
        }
        let total: f64 = imp.iter().sum();
        if total > 0.0 {
            for v in &mut imp {
                *v /= total;
            }
        }
        imp
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// Two features; class is 1 iff x0 > 2 and x1 > 1 (needs two splits).
    fn data() -> (Mat, Vec<usize>) {
        let pts: Vec<[f64; 2]> = (0..5)
            .flat_map(|a| (0..3).map(move |b| [f64::from(a), f64::from(b)]))
            .collect();
        let y = pts
            .iter()
            .map(|p| usize::from(p[0] > 2.0 && p[1] > 1.0))
            .collect();
        (Mat::from_fn(pts.len(), 2, |i, j| pts[i][j]), y)
    }

    #[test]
    fn full_tree_fits_training_data() {
        let (x, y) = data();
        let t = DecisionTree::fit(x.as_ref(), &y, &TreeOptions::default()).unwrap();
        assert_eq!(t.predict(x.as_ref()).unwrap(), y);
        // Root: 15 samples, 2 positive.
        assert_relative_eq!(t.nodes[0].impurity, 1.0 - (13.0f64.powi(2) + 4.0) / 225.0);
        assert_eq!(t.n_splits(), 2);
        assert_eq!(t.depth(), 2);
        // Best root split: x1 ≤ 1.5 (purifies 10 samples) — proxy −5·0.48 vs x0 ≤ 2.5 −6·(1−(4+16)/36)
        // = −2.4 vs −2.667, so x1 wins.
        assert_eq!(t.nodes[0].feature, 1);
        assert_relative_eq!(t.nodes[0].threshold, 1.5);
        // Pre-order numbering: root, left leaf, right subtree.
        assert_eq!(t.nodes[0].children, Some((1, 2)));
        assert!(t.nodes[1].children.is_none());
        let imp = t.feature_importances();
        assert_relative_eq!(imp.iter().sum::<f64>(), 1.0, epsilon = 1e-14);
        let text = t.to_text(&["a", "b"], &[]);
        assert!(text.starts_with("b < 1.5"));
    }

    #[test]
    fn depth_and_split_limits() {
        let (x, y) = data();
        let stump = DecisionTree::fit(
            x.as_ref(),
            &y,
            &TreeOptions {
                max_depth: Some(1),
                ..TreeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(stump.n_splits(), 1);
        let one = DecisionTree::fit(
            x.as_ref(),
            &y,
            &TreeOptions {
                max_splits: Some(1),
                ..TreeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(one.n_splits(), 1);
        assert_eq!(one.nodes[0].feature, stump.nodes[0].feature);
        let two = DecisionTree::fit(
            x.as_ref(),
            &y,
            &TreeOptions {
                max_splits: Some(5),
                ..TreeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(two.n_splits(), 2);
        assert_eq!(two.predict(x.as_ref()).unwrap(), y);
    }

    #[test]
    fn forest_learns_the_rule() {
        let (x, y) = data();
        let mut rng = StdRng::seed_from_u64(5);
        let f = RandomForest::fit(x.as_ref(), &y, 50, &TreeOptions::default(), &mut rng).unwrap();
        let acc = crate::accuracy(&y, &f.predict(x.as_ref()).unwrap());
        assert!(acc > 0.9, "accuracy {acc}");
        let imp = f.feature_importances();
        assert_relative_eq!(imp.iter().sum::<f64>(), 1.0, epsilon = 1e-12);
    }
}
