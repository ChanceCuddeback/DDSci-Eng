"""Export reference arrays for the Ch. 5 tests (clustering and classification).

Mirrors CH05_SEC01 ... CH05_SEC08 with fixed seeds and explicit initial conditions,
and writes output/reference/ch05_*.npy. The Rust tests feed the same inputs (the
exported data and SVD features) to `skeg-lab-classify`, so the deterministic algorithms
can be compared to rounding:

* k-means: scikit-learn `KMeans(init=<the book's guesses>, n_init=1, algorithm="lloyd")`.
* linkage and dendrogram: SciPy, for every linkage method; dendrogram leaf order,
  link coordinates and colors at the book's two thresholds.
* GMM: scikit-learn `GaussianMixture` started from explicit weights, means and
  precisions (computed from the true dog/cat labels, or from k-means labels for
  the AIC sweep), so EM runs from identical initial conditions.
* LDA/QDA: scikit-learn estimators. These normalize covariances by 1/n (pooled)
  and 1/n_k (per class); MATLAB's `classify` and the Rust code use 1/(n-K) and
  1/(n_k-1). The Rust test rescales before comparing.
* SVM: scikit-learn `SVC` (libsvm), solved to `tol=1e-10` so that decision values
  can be compared tightly; and at the default tolerance for cross-validation.
* trees: scikit-learn `DecisionTreeClassifier`. Ties between features are broken
  at random there, so the node statistics are compared, plus feature/threshold
  where no tie exists.
* random forests and the census tree are random: only summary statistics.

Notebook problems found along the way (printed below):

* CH05_SEC06 cross-validation offsets the cats by 60 (`r2[:60]+60`) instead of 80,
  as the book's MATLAB does, so 20 dogs are trained as cats; its error
  `sum(|class − truth|)/40·100` counts each mistake twice (labels are ±1).
* CH05_SEC08 labels the census importances wrongly: `get_dummies` moves the
  categorical columns to the end, but the bars are labelled in the original column
  order. It also averages (instead of summing) the one-hot importances per variable.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist
from sklearn import svm, tree
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _estimate_gaussian_parameters
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "reference" / "databook_python" / "DATA"
if not (DATA / "dogData_w.mat").exists():
    DATA = ROOT / "data"
arrays = {}


def load(name, var):
    return io.loadmat(DATA / name)[var].astype(float)


# --- 5.1: SVD features of dogs and cats (Codes 5.2-5.3) ---------------------------
dog, cat = load("dogData.mat", "dog"), load("catData.mat", "cat")
dog_w, cat_w = load("dogData_w.mat", "dog_wave"), load("catData_w.mat", "cat_wave")
CD = np.concatenate((dog, cat), axis=1)
CD2 = np.concatenate((dog_w, cat_w), axis=1)
u, s, vT = np.linalg.svd(CD - np.mean(CD), full_matrices=False)
u2, s2, vT2 = np.linalg.svd(CD2 - np.mean(CD2), full_matrices=False)
v, v2 = vT.T, vT2.T
arrays["ch05_s_raw"] = s
arrays["ch05_s_wave"] = s2
arrays["ch05_v_raw"] = v[:, :21]
arrays["ch05_v_wave"] = v2[:, :21]
arrays["ch05_u_wave"] = u2[:, :4]

# --- 5.3: k-means (Codes 5.5-5.7) ---------------------------------------------------
rng = np.random.default_rng(5)
n1, n2 = 100, 50
x = rng.standard_normal(n1 + n2)
y = 0.5 * rng.standard_normal(n1 + n2)
x2 = rng.standard_normal(n1 + n2) + 1
y2 = 0.2 * rng.standard_normal(n1 + n2) - 2
th = np.pi / 4
x3 = np.cos(th) * x2 - np.sin(th) * y2
y3 = np.sin(th) * x2 + np.cos(th) * y2
X1 = np.column_stack((x3[:n1], y3[:n1]))
X2 = np.column_stack((x[:n1], y[:n1]))
Y = np.concatenate((X1, X2))
arrays["ch05_kmeans_Y"] = Y
init = np.array([[-1.0, 0.0], [1.0, 0.0]])
km = KMeans(n_clusters=2, init=init, n_init=1, algorithm="lloyd").fit(Y)
arrays["ch05_kmeans_centers"] = km.cluster_centers_
arrays["ch05_kmeans_labels"] = km.labels_
arrays["ch05_kmeans_info"] = np.array([km.inertia_, km.n_iter_])
# The book's four hand-written Lloyd iterations (Code 5.6).
g = init.copy()
for _ in range(4):
    d = np.linalg.norm(Y[:, None, :] - g[None, :, :], axis=2)
    lab = (d[:, 0] >= d[:, 1]).astype(int)  # d1 < d2 -> class 1, else class 2
    g = np.array([Y[lab == c].mean(axis=0) for c in range(2)])
arrays["ch05_lloyd4"] = g
print(f"k-means: centers {km.cluster_centers_.tolist()}, {km.n_iter_} iterations")

# --- 5.4: dendrogram (Codes 5.8-5.9) ------------------------------------------------
Y3 = np.concatenate((X1[:50, :], X2[:50, :]))
arrays["ch05_dendro_Y3"] = Y3
D = pdist(Y3, metric="euclidean")
for method in ["single", "complete", "average", "weighted", "centroid", "median", "ward"]:
    arrays[f"ch05_linkage_{method}"] = hierarchy.linkage(D, method=method)
Z = arrays["ch05_linkage_average"]


def color_code(c):
    return -1 if c == "C0" else int(c[1:]) - 1


for tag, frac in [("85", 0.85), ("25", 0.25)]:
    dn = hierarchy.dendrogram(Z, p=100, color_threshold=frac * np.max(Z[:, 2]), no_plot=True)
    arrays[f"ch05_dendro_leaves_{tag}"] = np.array(dn["leaves"])
    arrays[f"ch05_dendro_icoord_{tag}"] = np.array(dn["icoord"])
    arrays[f"ch05_dendro_dcoord_{tag}"] = np.array(dn["dcoord"])
    arrays[f"ch05_dendro_colors_{tag}"] = np.array([color_code(c) for c in dn["color_list"]])
    arrays[f"ch05_fcluster_{tag}"] = hierarchy.fcluster(Z, frac * np.max(Z[:, 2]), "distance") - 1
leaves = arrays["ch05_dendro_leaves_85"]
wrong = np.sum(leaves[:50] >= 50) + np.sum(leaves[50:] < 50)
wrong = min(wrong, 100 - wrong)  # either cluster may come first
print(f"dendrogram: {wrong} of 100 leaves on the wrong side of the 50/50 line")
for metric in ["euclidean", "sqeuclidean", "cityblock", "chebyshev", "mahalanobis"]:
    arrays[f"ch05_pdist_{metric}"] = pdist(Y3[:20], metric=metric)

# --- 5.5: Gaussian mixture on wavelet PCs 2 and 4 (Code 5.10) -------------------------
dogcat = v2[:, [1, 3]]
truth = np.repeat([0, 1], 80)  # 0 = dog, 1 = cat


def init_from_labels(X, labels, k, cov_type):
    resp = np.zeros((len(X), k))
    resp[np.arange(len(X)), labels] = 1
    w, m, c = _estimate_gaussian_parameters(X, resp, 1e-6, cov_type)
    prec = np.linalg.inv(c) if cov_type == "full" else 1.0 / c
    return w / len(X), m, prec


w0, m0, p0 = init_from_labels(dogcat, truth, 2, "full")
gm = GaussianMixture(2, weights_init=w0, means_init=m0, precisions_init=p0).fit(dogcat)
arrays["ch05_gmm_weights"] = gm.weights_
arrays["ch05_gmm_means"] = gm.means_
arrays["ch05_gmm_covariances"] = gm.covariances_.reshape(2, 4)
arrays["ch05_gmm_info"] = np.array([gm.n_iter_, gm.lower_bound_, gm.aic(dogcat)])
gx = np.linspace(-0.15, 0.25)
gy = np.linspace(-0.25, 0.2)
GX, GY = np.meshgrid(gx, gy)
grid = np.column_stack((GX.ravel(), GY.ravel()))
arrays["ch05_gmm_grid"] = grid
arrays["ch05_gmm_logpdf"] = gm.score_samples(grid)
print(f"GMM: weights {gm.weights_}, means {gm.means_.tolist()}, AIC {gm.aic(dogcat):.4f} "
      f"(book: 0.3555/0.6445, AIC -792.8)")
aic = []
for k in range(1, 5):
    lab = KMeans(k, n_init=1, random_state=0).fit(dogcat).labels_
    arrays[f"ch05_gmm_diag_labels_{k}"] = lab
    wk, mk, pk = init_from_labels(dogcat, lab, k, "diag")
    g = GaussianMixture(k, covariance_type="diag", max_iter=500, weights_init=wk,
                        means_init=mk, precisions_init=pk).fit(dogcat)
    aic.append(g.aic(dogcat))
arrays["ch05_gmm_diag_aic"] = np.array(aic)
print(f"GMM diag AIC k=1..4: {np.round(aic, 2)}")

# --- 5.6: LDA and QDA (Codes 5.11-5.13) --------------------------------------------
label = np.repeat([1, 0], 60)  # dog = +1 -> class 1, cat = -1 -> class 0
tlabel = np.repeat([1, 0], 20)
for tag, vv in [("wave", v2), ("raw", v)]:
    xtrain = np.concatenate((vv[:60, [1, 3]], vv[80:140, [1, 3]]))
    test = np.concatenate((vv[60:80, [1, 3]], vv[140:160, [1, 3]]))
    lda = LinearDiscriminantAnalysis().fit(xtrain, label)
    pred = lda.predict(test)
    arrays[f"ch05_lda_{tag}_coef"] = np.concatenate((lda.coef_[0], lda.intercept_))
    arrays[f"ch05_lda_{tag}_pred"] = pred
    qda = QuadraticDiscriminantAnalysis().fit(xtrain, label)
    arrays[f"ch05_qda_{tag}_pred"] = qda.predict(test)
    arrays[f"ch05_qda_{tag}_decision"] = qda.decision_function(test)
    dogs_wrong = np.sum(pred[:20] != 1)
    cats_wrong = np.sum(pred[20:] != 0)
    print(f"LDA ({tag}): accuracy {np.mean(pred == tlabel):.3f}; {cats_wrong}/20 cats and "
          f"{dogs_wrong}/20 dogs mislabeled")
# The notebook's cross-validation, as written (cats offset by 60, double-counted error)
# and corrected.
rng = np.random.default_rng(0)
for offset, name in [(60, "notebook"), (80, "corrected")]:
    E = []
    for _ in range(100):
        r1, r2 = rng.permutation(80), rng.permutation(80)
        tr = np.concatenate((r1[:60], r2[:60] + offset))
        te = np.concatenate((r1[60:], r2[60:] + offset))
        cls = LinearDiscriminantAnalysis().fit(v2[tr][:, [1, 3]], label).predict(v2[te][:, [1, 3]])
        E.append(np.mean(cls != tlabel))
    print(f"LDA cross-validation ({name}): mean error {100 * np.mean(E):.1f}% "
          f"(the notebook's formula reports {200 * np.mean(E):.1f}%)")

# --- 5.7: SVM (Code 5.14) -----------------------------------------------------------
features = np.arange(1, 21)
xtrain = np.concatenate((v2[:60, features], v2[80:140, features]))
test = np.concatenate((v2[60:80, features], v2[140:160, features]))
arrays["ch05_svm_xtrain"] = xtrain
arrays["ch05_svm_test"] = test
for kname, model in [("linear", svm.SVC(kernel="linear", tol=1e-10)),
                     ("rbf", svm.SVC(kernel="rbf", gamma="auto", tol=1e-10))]:
    model.fit(xtrain, label)
    arrays[f"ch05_svm_{kname}_decision"] = model.decision_function(test)
    arrays[f"ch05_svm_{kname}_support"] = np.sort(model.support_)
    arrays[f"ch05_svm_{kname}_intercept"] = model.intercept_
    acc = np.mean(model.predict(test) == tlabel)
    print(f"SVM ({kname}): {len(model.support_)} support vectors, test accuracy {acc:.3f}")
cv = cross_val_score(svm.SVC(kernel="rbf", gamma="auto"), xtrain, label, cv=10)
arrays["ch05_svm_rbf_cv"] = cv
print(f"SVM (rbf) 10-fold loss {1 - cv.mean():.4f}")
folds = [te for _, te in StratifiedKFold(10).split(xtrain, label)]
arrays["ch05_folds_test0"] = folds[0]
arrays["ch05_folds_test9"] = folds[9]

# --- 5.8: trees and random forests (Codes 5.15-5.17) -------------------------------
iris = io.loadmat(DATA / "fisheriris.mat")
meas = iris["meas"].astype(float)
species = np.repeat([0, 1, 2], 50)
arrays["ch05_iris_meas"] = meas


def tree_arrays(prefix, t):
    tt = t.tree_
    arrays[f"{prefix}_n"] = tt.n_node_samples
    arrays[f"{prefix}_impurity"] = tt.impurity
    arrays[f"{prefix}_feature"] = tt.feature
    arrays[f"{prefix}_threshold"] = tt.threshold
    arrays[f"{prefix}_left"] = tt.children_left


# The root split ties: petal length < 2.45 and petal width < 0.8 both isolate the
# setosa exactly. scikit-learn breaks ties by its random feature order; skeg-lab-classify
# takes the lowest feature index, so use a seed that picks petal length (as MATLAB).
seed = next(s for s in range(100) if tree.DecisionTreeClassifier(
    max_depth=3, random_state=s).fit(meas, species).tree_.feature[0] == 2)
dt = tree.DecisionTreeClassifier(max_depth=3, random_state=seed).fit(meas, species)
tree_arrays("ch05_tree_iris", dt)
arrays["ch05_tree_iris_cv"] = cross_val_score(dt, meas, species, cv=10)
print(f"iris tree (max_depth 3): features {dt.tree_.feature.tolist()}, "
      f"10-fold error {1 - arrays['ch05_tree_iris_cv'].mean():.4f}")
dt2 = tree.DecisionTreeClassifier(max_depth=2, random_state=0).fit(xtrain, label)
tree_arrays("ch05_tree_dogcat", dt2)
arrays["ch05_tree_dogcat_cv"] = cross_val_score(dt2, xtrain, label, cv=10)
print(f"dog/cat tree (max_depth 2): features {dt2.tree_.feature.tolist()}, thresholds "
      f"{np.round(dt2.tree_.threshold, 4).tolist()}, 10-fold error "
      f"{1 - arrays['ch05_tree_dogcat_cv'].mean():.4f}")
rf_cv = [cross_val_score(RandomForestClassifier(500, random_state=s), xtrain, label, cv=10).mean()
         for s in range(5)]
arrays["ch05_forest_dogcat_cv"] = np.array(rf_cv)
print(f"dog/cat random forest (500 trees): 10-fold error {1 - np.mean(rf_cv):.4f} "
      f"(5 seeds: {np.round(1 - np.array(rf_cv), 4)})")

census = pd.read_csv(DATA / "census1994.csv")
cols = ["age", "workClass", "education_num", "marital_status", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "salary"]
census = pd.get_dummies(census.loc[:, cols],
                        columns=["workClass", "marital_status", "race", "sex", "salary"])
Xc = census.drop(["salary_>50K", "salary_<=50K"], axis=1)
yc = census["salary_>50K"].astype(int).to_numpy()
print("census one-hot columns:", list(Xc.columns))
groups = {c: [i for i, name in enumerate(Xc.columns) if name == c or name.startswith(c + "_")]
          for c in cols[:-1]}
imps = []
for s in range(5):
    imp = tree.DecisionTreeClassifier(random_state=s).fit(Xc.to_numpy(float), yc).feature_importances_
    imps.append([imp[groups[c]].sum() for c in cols[:-1]])
arrays["ch05_census_importance"] = np.mean(imps, axis=0)
print("census tree importances (summed per variable, mean of 5 seeds):",
      dict(zip(cols[:-1], np.round(np.mean(imps, axis=0), 4))))

for name, a in arrays.items():
    np.save(OUT / f"{name}.npy", np.asarray(a, dtype=float))
print(f"wrote {len(arrays)} arrays to {OUT}")
