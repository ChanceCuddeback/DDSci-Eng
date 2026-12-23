//! Compare the Chapter 5 implementations with scikit-learn and SciPy
//! (`py/ch05_classify_reference.py`).
//! Run `pixi run test-ref` (exports the arrays, then runs ignored tests).
//!
//! The algorithm tests feed the exported inputs (NumPy's SVD features, the seeded
//! point clouds, the initial conditions) to `skeg-lab-classify`, so they test the
//! algorithms, not the random draws or the arbitrary signs of singular vectors.
//! Deterministic algorithms must agree to rounding; random ones (forests, the
//! census tree with its feature ties) only statistically.

use ch05_classify::{features, load_census, load_dogs_cats, load_dogs_cats_wavelet, load_iris};
use skeg_lab::Mat;
use skeg_lab::classify::{
    CovarianceType, DecisionTree, Dendrogram, GaussianMixture, GmmOptions, KMeans, KMeansOptions,
    Kernel, Lda, Linkage, Metric, Qda, RandomForest, Svm, SvmOptions, TreeOptions,
    cross_val_accuracy, fcluster_distance, linkage, pdist, stratified_kfold,
};
use skeg_lab_examples::reference_array;

fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(name);
    let r = shape[0];
    let c = shape.get(1).copied().unwrap_or(1);
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

fn reference_vec(name: &str) -> Vec<f64> {
    reference_array(name).1
}

fn reference_usize(name: &str) -> Vec<usize> {
    reference_vec(name).iter().map(|&v| v as usize).collect()
}

/// `max |got − want| / max |want|`.
fn assert_close(name: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    let err = got
        .iter()
        .zip(want)
        .fold(0.0f64, |m, (g, w)| m.max((g - w).abs()))
        / scale;
    println!("{name}: max relative error {err:.2e}");
    assert!(
        err <= tol,
        "{name}: error {err:e}\n got {got:?}\nwant {want:?}"
    );
}

fn entries(m: &Mat) -> Vec<f64> {
    skeg_lab::core::linalg::entries(m.as_ref()).collect()
}

/// Entries in row-major order (NumPy's C order).
fn rows(m: &Mat) -> Vec<f64> {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)]))
        .collect()
}

fn cols(m: &Mat, rows: &[usize], c: &[usize]) -> Mat {
    Mat::from_fn(rows.len(), c.len(), |i, j| m[(rows[i], c[j])])
}

/// NumPy's dog/cat split of the exported features: (xtrain, labels, test, truth).
fn split(v: &Mat, c: &[usize]) -> (Mat, Vec<usize>, Mat, Vec<usize>) {
    let train: Vec<usize> = (0..60).chain(80..140).collect();
    let test: Vec<usize> = (60..80).chain(140..160).collect();
    let lab = |i: &usize| usize::from(*i < 80);
    (
        cols(v, &train, c),
        train.iter().map(lab).collect(),
        cols(v, &test, c),
        test.iter().map(lab).collect(),
    )
}

#[test]
#[ignore = "needs the book data and output/reference from `pixi run export-ref`"]
fn svd_features_match_numpy() {
    for (tag, cd) in [
        ("raw", load_dogs_cats().unwrap()),
        ("wave", load_dogs_cats_wavelet().unwrap()),
    ] {
        let svd = features(cd.as_ref()).unwrap();
        let s = reference_vec(&format!("ch05_s_{tag}"));
        // Below ~1e-12 σ₁ faer's SVD of these long matrices loses accuracy; the
        // examples use the leading 21 modes.
        assert_close(&format!("s ({tag})"), &svd.s[..21], &s[..21], 1e-12);
        let v = reference(&format!("ch05_v_{tag}"));
        let mut flips = 0;
        let mut got = Vec::new();
        for k in 0..21 {
            let dot: f64 = (0..160).map(|i| v[(i, k)] * svd.v[(i, k)]).sum();
            flips += usize::from(dot < 0.0);
            got.extend((0..160).map(|i| dot.signum() * svd.v[(i, k)]));
        }
        println!("{tag}: {flips} of 21 modes have the opposite sign to NumPy's");
        assert_close(&format!("v up to sign ({tag})"), &got, &entries(&v), 1e-9);
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn kmeans_matches_sklearn() {
    let y = reference("ch05_kmeans_Y");
    let init = Mat::from_fn(2, 2, |i, j| if j == 0 { [-1.0, 1.0][i] } else { 0.0 });
    let km = KMeans::lloyd(y.as_ref(), init.as_ref(), &KMeansOptions::default()).unwrap();
    let info = reference_vec("ch05_kmeans_info");
    assert_close(
        "centers",
        &entries(&km.centers),
        &entries(&reference("ch05_kmeans_centers")),
        1e-13,
    );
    assert_eq!(km.labels, reference_usize("ch05_kmeans_labels"));
    assert_close("inertia", &[km.inertia], &[info[0]], 1e-12);
    assert_eq!(km.n_iter, info[1] as usize, "iterations");
    // Code 5.6: four hand-written Lloyd updates.
    let opts = KMeansOptions {
        max_iter: 4,
        tol: 0.0,
        ..KMeansOptions::default()
    };
    let four = KMeans::lloyd(y.as_ref(), init.as_ref(), &opts).unwrap();
    assert_eq!(four.history.len(), 5);
    assert_close(
        "Lloyd x4",
        &entries(&four.history[4]),
        &entries(&reference("ch05_lloyd4")),
        1e-13,
    );
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn linkage_matches_scipy() {
    let y3 = reference("ch05_dendro_Y3");
    let d = pdist(y3.as_ref(), Metric::Euclidean).unwrap();
    for (name, method) in [
        ("single", Linkage::Single),
        ("complete", Linkage::Complete),
        ("average", Linkage::Average),
        ("weighted", Linkage::Weighted),
        ("centroid", Linkage::Centroid),
        ("median", Linkage::Median),
        ("ward", Linkage::Ward),
    ] {
        let z = linkage(&d, method).unwrap();
        let want = reference(&format!("ch05_linkage_{name}"));
        let ids = |m: &Mat| {
            (0..m.nrows())
                .flat_map(|t| [m[(t, 0)], m[(t, 1)], m[(t, 3)]])
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&z), ids(&want), "{name}: merge order");
        let dist = |m: &Mat| (0..m.nrows()).map(|t| m[(t, 2)]).collect::<Vec<_>>();
        assert_close(&format!("linkage {name}"), &dist(&z), &dist(&want), 1e-13);
    }
    let sub = Mat::from_fn(20, 2, |i, j| y3[(i, j)]);
    for (name, metric) in [
        ("euclidean", Metric::Euclidean),
        ("sqeuclidean", Metric::SqEuclidean),
        ("cityblock", Metric::Cityblock),
        ("chebyshev", Metric::Chebyshev),
        ("mahalanobis", Metric::Mahalanobis),
    ] {
        let got = pdist(sub.as_ref(), metric).unwrap();
        assert_close(
            &format!("pdist {name}"),
            &got,
            &reference_vec(&format!("ch05_pdist_{name}")),
            1e-13,
        );
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn dendrogram_matches_scipy() {
    let z = reference("ch05_linkage_average");
    let zmax = (0..z.nrows()).map(|t| z[(t, 2)]).fold(0.0, f64::max);
    for (tag, frac) in [("85", 0.85), ("25", 0.25)] {
        let dn = Dendrogram::new(z.as_ref(), frac * zmax).unwrap();
        assert_eq!(
            dn.leaves,
            reference_usize(&format!("ch05_dendro_leaves_{tag}")),
            "leaves {tag}"
        );
        let ic: Vec<f64> = dn.icoord.iter().flatten().copied().collect();
        let dc: Vec<f64> = dn.dcoord.iter().flatten().copied().collect();
        assert_close(
            &format!("icoord {tag}"),
            &ic,
            &rows(&reference(&format!("ch05_dendro_icoord_{tag}"))),
            1e-15,
        );
        assert_close(
            &format!("dcoord {tag}"),
            &dc,
            &rows(&reference(&format!("ch05_dendro_dcoord_{tag}"))),
            1e-15,
        );
        let colors: Vec<f64> = dn
            .colors
            .iter()
            .map(|c| c.map_or(-1.0, |k| (k % 9) as f64))
            .collect();
        assert_eq!(
            colors,
            reference_vec(&format!("ch05_dendro_colors_{tag}")),
            "colors {tag}"
        );
        // Flat clusters: same partition (SciPy numbers them differently).
        let got = fcluster_distance(z.as_ref(), frac * zmax).unwrap();
        let want = reference_usize(&format!("ch05_fcluster_{tag}"));
        for i in 0..got.len() {
            for j in 0..i {
                assert_eq!(
                    got[i] == got[j],
                    want[i] == want[j],
                    "fcluster {tag}: points {i}, {j}"
                );
            }
        }
        println!("dendrogram {tag}: leaves, coordinates, colors and flat clusters match");
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn gmm_matches_sklearn() {
    let v = reference("ch05_v_wave");
    let all: Vec<usize> = (0..160).collect();
    let dogcat = cols(&v, &all, &[1, 3]);
    let truth: Vec<usize> = (0..160).map(|i| usize::from(i >= 80)).collect();
    let gm = GaussianMixture::fit_from_labels(dogcat.as_ref(), &truth, 2, &GmmOptions::default())
        .unwrap();
    let info = reference_vec("ch05_gmm_info");
    assert_eq!(gm.n_iter, info[0] as usize, "EM iterations");
    assert_close(
        "weights",
        &gm.weights,
        &reference_vec("ch05_gmm_weights"),
        1e-9,
    );
    assert_close(
        "means",
        &entries(&gm.means),
        &entries(&reference("ch05_gmm_means")),
        1e-9,
    );
    let cov: Vec<f64> = (0..2)
        .flat_map(|p| {
            let c = &gm.covariances[p];
            [c[(0, 0)], c[(0, 1)], c[(1, 0)], c[(1, 1)]]
        })
        .collect();
    // ch05_gmm_covariances is (2, 4) in C order: row p = cov_p flattened.
    let want_c = reference("ch05_gmm_covariances");
    let want_cov: Vec<f64> = (0..2)
        .flat_map(|p| (0..4).map(move |k| (p, k)))
        .map(|(p, k)| want_c[(p, k)])
        .collect();
    assert_close("covariances", &cov, &want_cov, 1e-9);
    assert_close("lower bound", &[gm.lower_bound], &[info[1]], 1e-12);
    assert_close(
        "AIC",
        &[gm.aic(dogcat.as_ref()).unwrap()],
        &[info[2]],
        1e-12,
    );
    let grid = reference("ch05_gmm_grid");
    assert_close(
        "log pdf on grid",
        &gm.log_pdf(grid.as_ref()).unwrap(),
        &reference_vec("ch05_gmm_logpdf"),
        1e-9,
    );
    // AIC sweep of diagonal models from k-means labels.
    let diag = GmmOptions {
        covariance_type: CovarianceType::Diag,
        max_iter: 500,
        ..GmmOptions::default()
    };
    let aic: Vec<f64> = (1..=4)
        .map(|k| {
            let lab = reference_usize(&format!("ch05_gmm_diag_labels_{k}"));
            GaussianMixture::fit_from_labels(dogcat.as_ref(), &lab, k, &diag)
                .unwrap()
                .aic(dogcat.as_ref())
                .unwrap()
        })
        .collect();
    assert_close(
        "diagonal AIC k = 1..4",
        &aic,
        &reference_vec("ch05_gmm_diag_aic"),
        1e-9,
    );
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn discriminants_match_sklearn() {
    for tag in ["wave", "raw"] {
        let v = reference(&format!("ch05_v_{tag}"));
        let (xtrain, label, test, _) = split(&v, &[1, 3]);
        let lda = Lda::fit(xtrain.as_ref(), &label).unwrap();
        let (w, b) = lda.boundary().unwrap();
        // scikit-learn (1.10) pools the covariance with 1/n, MATLAB's `classify`
        // (and `Lda`) with 1/(n − K): the slopes differ by n/(n − K) = 120/118, the
        // boundary is the same for equal priors.
        let f = 120.0 / 118.0;
        assert_close(
            &format!("LDA {tag} coef, intercept (× n/(n−K))"),
            &[f * w[0], f * w[1], f * b],
            &reference_vec(&format!("ch05_lda_{tag}_coef")),
            1e-12,
        );
        let pred: Vec<f64> = lda
            .predict(test.as_ref())
            .unwrap()
            .iter()
            .map(|&c| c as f64)
            .collect();
        assert_eq!(
            pred,
            reference_vec(&format!("ch05_lda_{tag}_pred")),
            "LDA {tag} labels"
        );
        let qda = Qda::fit(xtrain.as_ref(), &label).unwrap();
        // Likewise scikit-learn's QDA normalizes each class covariance by 1/n_k, `Qda`
        // (like MATLAB) by 1/(n_k − 1): rebuild scikit-learn's decision values from
        // the fitted means and priors with Σ_c (n_k − 1)/n_k.
        let dec: Vec<f64> = (0..test.nrows())
            .map(|i| {
                let score = |c: usize| {
                    let f = 59.0 / 60.0;
                    let s = &qda.covariances[c];
                    let (a, b, d) = (f * s[(0, 0)], f * s[(0, 1)], f * s[(1, 1)]);
                    let det = a * d - b * b;
                    let (u, w) = (
                        test[(i, 0)] - qda.means[(c, 0)],
                        test[(i, 1)] - qda.means[(c, 1)],
                    );
                    let q = (d * u * u - 2.0 * b * u * w + a * w * w) / det;
                    -0.5 * q - 0.5 * det.ln() + qda.priors[c].ln()
                };
                score(1) - score(0)
            })
            .collect();
        assert_close(
            &format!("QDA {tag} decision (Σ × (n_k−1)/n_k)"),
            &dec,
            &reference_vec(&format!("ch05_qda_{tag}_decision")),
            1e-11,
        );
        let qp: Vec<f64> = qda
            .predict(test.as_ref())
            .unwrap()
            .iter()
            .map(|&c| c as f64)
            .collect();
        assert_eq!(
            qp,
            reference_vec(&format!("ch05_qda_{tag}_pred")),
            "QDA {tag} labels"
        );
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn svm_matches_libsvm() {
    let xtrain = reference("ch05_svm_xtrain");
    let test = reference("ch05_svm_test");
    let label: Vec<usize> = (0..120).map(|i| usize::from(i < 60)).collect();
    let tight = SvmOptions {
        tol: 1e-10,
        ..SvmOptions::default()
    };
    for (name, kernel) in [
        ("linear", Kernel::Linear),
        ("rbf", Kernel::Rbf { gamma: 1.0 / 20.0 }),
    ] {
        let svm = Svm::fit(xtrain.as_ref(), &label, kernel, &tight).unwrap();
        let sv: Vec<f64> = svm.support.iter().map(|&i| i as f64).collect();
        assert_eq!(
            sv,
            reference_vec(&format!("ch05_svm_{name}_support")),
            "{name}: support vectors"
        );
        let dec = svm.decision_function(test.as_ref()).unwrap();
        assert_close(
            &format!("SVM {name} decision values"),
            &dec,
            &reference_vec(&format!("ch05_svm_{name}_decision")),
            1e-6,
        );
        assert_close(
            &format!("SVM {name} intercept"),
            &[svm.intercept],
            &reference_vec(&format!("ch05_svm_{name}_intercept")),
            1e-5,
        );
    }
    // cross_val_score(SVC(rbf, gamma='auto'), cv=10) at the default tolerance.
    let cv = cross_val_accuracy(xtrain.as_ref(), &label, 10, |xt, yt, xe| {
        Svm::fit(
            xt,
            yt,
            Kernel::Rbf { gamma: 1.0 / 20.0 },
            &SvmOptions::default(),
        )?
        .predict(xe)
    })
    .unwrap();
    assert_close(
        "SVM rbf 10-fold accuracies",
        &cv,
        &reference_vec("ch05_svm_rbf_cv"),
        1e-15,
    );
    let folds = stratified_kfold(&label, 10).unwrap();
    assert_eq!(folds[0].test, reference_usize("ch05_folds_test0"));
    assert_eq!(folds[9].test, reference_usize("ch05_folds_test9"));
}

/// Compare a tree node by node with scikit-learn's `tree_` arrays.
fn check_tree(prefix: &str, t: &DecisionTree) {
    let n: Vec<f64> = t.nodes.iter().map(|nd| nd.n_samples as f64).collect();
    assert_eq!(
        n,
        reference_vec(&format!("{prefix}_n")),
        "{prefix}: node sizes"
    );
    let imp: Vec<f64> = t.nodes.iter().map(|nd| nd.impurity).collect();
    assert_close(
        &format!("{prefix} impurity"),
        &imp,
        &reference_vec(&format!("{prefix}_impurity")),
        1e-14,
    );
    let feat: Vec<f64> = t
        .nodes
        .iter()
        .map(|nd| nd.children.map_or(-2.0, |_| nd.feature as f64))
        .collect();
    assert_eq!(
        feat,
        reference_vec(&format!("{prefix}_feature")),
        "{prefix}: features"
    );
    let thr: Vec<f64> = t
        .nodes
        .iter()
        .map(|nd| nd.children.map_or(-2.0, |_| nd.threshold))
        .collect();
    // scikit-learn casts X to float32, so its midpoints carry float32 rounding.
    assert_close(
        &format!("{prefix} thresholds"),
        &thr,
        &reference_vec(&format!("{prefix}_threshold")),
        1e-6,
    );
    let left: Vec<f64> = t
        .nodes
        .iter()
        .map(|nd| nd.children.map_or(-1.0, |(l, _)| l as f64))
        .collect();
    assert_eq!(
        left,
        reference_vec(&format!("{prefix}_left")),
        "{prefix}: structure"
    );
}

#[test]
#[ignore = "needs the book data and output/reference from `pixi run export-ref`"]
fn trees_match_sklearn() {
    let meas = load_iris().unwrap();
    assert_close(
        "iris data",
        &entries(&meas),
        &entries(&reference("ch05_iris_meas")),
        0.0,
    );
    let species: Vec<usize> = (0..150).map(|i| i / 50).collect();
    let depth3 = TreeOptions {
        max_depth: Some(3),
        ..TreeOptions::default()
    };
    check_tree(
        "ch05_tree_iris",
        &DecisionTree::fit(meas.as_ref(), &species, &depth3).unwrap(),
    );
    let cv = cross_val_accuracy(meas.as_ref(), &species, 10, |xt, yt, xe| {
        DecisionTree::fit(xt, yt, &depth3)?.predict(xe)
    })
    .unwrap();
    assert_close(
        "iris tree 10-fold accuracies",
        &cv,
        &reference_vec("ch05_tree_iris_cv"),
        1e-15,
    );

    let xtrain = reference("ch05_svm_xtrain");
    let label: Vec<usize> = (0..120).map(|i| usize::from(i < 60)).collect();
    let depth2 = TreeOptions {
        max_depth: Some(2),
        ..TreeOptions::default()
    };
    check_tree(
        "ch05_tree_dogcat",
        &DecisionTree::fit(xtrain.as_ref(), &label, &depth2).unwrap(),
    );
    let cv = cross_val_accuracy(xtrain.as_ref(), &label, 10, |xt, yt, xe| {
        DecisionTree::fit(xt, yt, &depth2)?.predict(xe)
    })
    .unwrap();
    assert_close(
        "dog/cat tree 10-fold accuracies",
        &cv,
        &reference_vec("ch05_tree_dogcat_cv"),
        1e-15,
    );
}

#[test]
#[ignore = "needs the book data and output/reference from `pixi run export-ref`"]
fn random_parts_agree_statistically() {
    // Random forest, 500 trees: mean 10-fold accuracy over 3 seeds vs scikit-learn's
    // over 5 seeds.
    let xtrain = reference("ch05_svm_xtrain");
    let label: Vec<usize> = (0..120).map(|i| usize::from(i < 60)).collect();
    let mut accs = Vec::new();
    for seed in 0..3 {
        let mut r = ch05_classify::rng(seed);
        let cv = cross_val_accuracy(xtrain.as_ref(), &label, 10, |xt, yt, xe| {
            RandomForest::fit(xt, yt, 500, &TreeOptions::default(), &mut r)?.predict(xe)
        })
        .unwrap();
        accs.push(cv.iter().sum::<f64>() / cv.len() as f64);
    }
    let ours = accs.iter().sum::<f64>() / accs.len() as f64;
    let sk = reference_vec("ch05_forest_dogcat_cv");
    let theirs = sk.iter().sum::<f64>() / sk.len() as f64;
    println!(
        "random forest 10-fold accuracy: skeg-lab {ours:.4} ({accs:.4?}), scikit-learn {theirs:.4} ({sk:.4?})"
    );
    assert!(
        (ours - theirs).abs() < 0.04,
        "forest accuracy {ours} vs {theirs}"
    );

    // Census: full CART tree importances per variable. scikit-learn breaks the many
    // exact ties at random (mean of 5 seeds); this crate takes the lowest column.
    let census = load_census().unwrap();
    let t = DecisionTree::fit(census.x.as_ref(), &census.y, &TreeOptions::default()).unwrap();
    let imp = t.feature_importances();
    let per_var: Vec<f64> = census
        .variables
        .iter()
        .map(|(_, c)| c.iter().map(|&j| imp[j]).sum())
        .collect();
    let want = reference_vec("ch05_census_importance");
    let diff = per_var
        .iter()
        .zip(&want)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    println!(
        "census importances: skeg-lab {per_var:.4?}\n              scikit-learn {want:.4?}\n max difference {diff:.4}"
    );
    assert!(diff < 0.03, "census importances differ by {diff}");
    assert_eq!(census.x.ncols(), 28);
}
