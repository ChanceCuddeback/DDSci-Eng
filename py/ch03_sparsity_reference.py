"""Export reference arrays for the Ch. 3 (sparsity and compressed sensing) examples.

Each block mirrors one notebook in reference/databook_python/CH03, with a fixed
seed where the notebook draws random numbers. The random inputs are saved too, so
the Rust tests solve exactly the same problems.

The notebooks solve their convex programs with SLSQP, which stops far from the
optimum. Here they are solved with cvxpy (Clarabel, interior point), as the book's
MATLAB code does with CVX. Equality-constrained solutions are then polished by
least squares on the detected support, which makes them exact to rounding.

Section 3.8 (sparse sensor placement) has no notebook; its block follows the text.

Run: pixi run export-ref
Writes output/reference/ch03_*.npy, which the ignored tests in
examples/ch03-sparsity/tests/ compare against.
"""
from pathlib import Path

import cvxpy as cp
import numpy as np
import scipy.io
import scipy.linalg
from matplotlib.image import imread
from scipy.fftpack import dct, idct
from skimage.transform import resize
from sklearn import linear_model, model_selection

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "reference" / "databook_python" / "DATA"
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)

CLARABEL = dict(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12,
                max_iter=500)


def save(name, arr):
    np.save(OUT / f"ch03_{name}.npy", np.ascontiguousarray(np.asarray(arr, dtype=np.float64)))


def basis_pursuit(theta, y):
    """min ||s||_1 s.t. theta s = y, polished on the support."""
    s = cp.Variable(theta.shape[1])
    cp.Problem(cp.Minimize(cp.norm1(s)), [theta @ s == y]).solve(**CLARABEL)
    s = s.value
    support = np.abs(s) > 1e-6 * np.max(np.abs(s))
    exact = np.zeros_like(s)
    exact[support] = np.linalg.lstsq(theta[:, support], y, rcond=None)[0]
    return exact


def bpdn(theta, y, eps):
    """min ||s||_1 s.t. ||theta s - y||_2 <= eps, polished on the support.

    On support S with signs sigma the optimality conditions give
    s_S = s_LS - lam G^-1 sigma (G = theta_S' theta_S), with lam fixed by
    ||r_LS||^2 + lam^2 ||theta_S G^-1 sigma||^2 = eps^2. The support is the largest
    drop in the sorted magnitudes; the result is kept only if it is certified
    (signs match and |theta' r| <= lam everywhere).
    """
    s = cp.Variable(theta.shape[1])
    cp.Problem(cp.Minimize(cp.norm1(s)), [cp.norm(theta @ s - y, 2) <= eps]).solve(**CLARABEL)
    s = s.value
    mags = np.sort(np.abs(s))[::-1]
    k = int(np.argmax(mags[:-1] / np.maximum(mags[1:], 1e-300))) + 1
    S = np.sort(np.argsort(-np.abs(s))[:k])
    P = np.linalg.pinv(theta[:, S])
    sigma = np.sign(s[S])
    s_ls = P @ y
    w = P @ (P.T @ sigma)
    r_ls = y - theta[:, S] @ s_ls
    lam = np.sqrt((eps ** 2 - r_ls @ r_ls) / np.sum((theta[:, S] @ w) ** 2))
    vals = s_ls - lam * w
    corr = theta.T @ (y - theta[:, S] @ vals)
    noise = 1e-12 * np.linalg.norm(y) * np.max(np.linalg.norm(theta, axis=0))  # rounding in theta' r
    assert np.all(np.sign(vals) == sigma) and np.max(np.abs(corr)) <= lam * (1 + 1e-9) + noise, "not certified"
    exact = np.zeros_like(s)
    exact[S] = vals
    return exact


def cosamp(theta, y, k, tol, max_iter):
    """CoSaMP (Needell & Tropp 2009); ties in |correlation| go to the lower index."""
    n = theta.shape[1]
    x = np.zeros(n)
    v = y.copy()
    for _ in range(max_iter):
        proxy = theta.T @ v
        omega = np.argsort(-np.abs(proxy), kind="stable")[: 2 * k]
        support = np.union1d(omega, np.flatnonzero(x))
        b = np.linalg.lstsq(theta[:, support], y, rcond=None)[0]
        full = np.zeros(n)
        full[support] = b
        x = np.zeros(n)
        keep = np.argsort(-np.abs(full), kind="stable")[:k]
        x[keep] = full[keep]
        v = y - theta @ x
        if np.linalg.norm(v) / np.linalg.norm(y) < tol:
            break
    return x


# --- CH03_SEC01_Compress: keep the largest 5% of the jelly image's FFT ---
A = imread(DATA / "jelly.jpg")
Abw = np.mean(A, -1) / 255  # [0, 1], as the Rust loader
At = np.fft.fft2(Abw)
Bt = np.sort(np.abs(np.reshape(At, -1)))
keep = 0.05
thresh = Bt[int(np.floor((1 - keep) * len(Bt)))]
ind = np.abs(At) > thresh
save("jelly_kept", [np.count_nonzero(ind)])
save("jelly_compressed", np.real(np.fft.ifft2(At * ind))[::8, ::8])
print(f"jelly: {Abw.shape}, kept {np.count_nonzero(ind)} coefficients")

# --- CH03_SEC03_1_Underdetermined: minimum L1 vs minimum L2 norm solutions ---
rng = np.random.default_rng(3)
n, p = 1000, 200
Theta = rng.standard_normal((p, n))
y = rng.standard_normal(p)
save("under_theta", Theta)
save("under_y", y)
save("under_s_l1", basis_pursuit(Theta, y))
save("under_s_l2", np.linalg.pinv(Theta) @ y)
print("underdetermined: done")

# --- CH03_SEC03_2_AudioCS: two tones from 128 random samples ---
rng = np.random.default_rng(32)
n = 4096
t = np.linspace(0, 1, n)
x = np.cos(2 * 97 * np.pi * t) + np.cos(2 * 777 * np.pi * t)
p = 128
perm = np.floor(rng.random(p) * n).astype(int)
y = x[perm]
Psi = dct(np.identity(n))
Theta = Psi[perm, :]
s = cosamp(Theta, y, 10, 1e-10, 10)
save("audio_perm", perm)
save("audio_psi_rows", Theta)
save("audio_s_cosamp", s)
save("audio_x_cosamp", idct(s))
s = basis_pursuit(Theta, y)
save("audio_s_bp", s)
save("audio_x_bp", idct(s))
print(f"audio CS: CoSaMP support {np.flatnonzero(np.load(OUT / 'ch03_audio_s_cosamp.npy'))}, BP {np.count_nonzero(s)} nonzeros")

# --- CH03_SEC04_Matrices: point measurements of a 3-sparse DCT signal ---
rng = np.random.default_rng(14)
p, n = 14, 32
Psi = dct(np.identity(n))
perm = rng.permutation(n)[:p]
C = np.identity(n)[perm, :]
s = np.zeros(n)
s[2], s[13], s[27] = 1.4, 0.7, 2.2
Theta = C @ Psi
y = Theta @ s
save("mat_psi", Psi)
save("mat_idct", idct(np.identity(n)))
save("mat_perm", perm)
save("mat_s_l2", np.linalg.pinv(Theta) @ y)
save("mat_s_l1", basis_pursuit(Theta, y))
G = rng.standard_normal((p, n))
save("mat_gauss", G)
save("mat_gauss_s_l1", basis_pursuit(G @ Psi, G @ Psi @ s))
print("matrices: done")

# --- CH03_SEC05_1_RobustRegression: L1 fit ignores an outlier ---
rng = np.random.default_rng(25)
x = np.sort(4 * (rng.random((25, 1)) - 0.5), axis=0)
b = 0.9 * x + 0.1 * rng.standard_normal((len(x), 1))
atrue = np.linalg.lstsq(x, b, rcond=None)[0].item(0)
save("robust_b_clean", b)
b[-1] = -5.5
acorrupt = np.linalg.lstsq(x, b, rcond=None)[0].item(0)
a = cp.Variable()
cp.Problem(cp.Minimize(cp.norm1(a * x[:, 0] - b[:, 0]))).solve(**CLARABEL)
# The L1 line interpolates one data point: polish to it.
r = np.abs(a.value * x[:, 0] - b[:, 0])
i = np.argmin(r)
aL1 = b[i, 0] / x[i, 0]
save("robust_x", x)
save("robust_b", b)
save("robust_slopes", [atrue, acorrupt, aL1])
print(f"robust regression: true {atrue:.4f}, corrupt {acorrupt:.4f}, L1 {aL1:.4f}")

# --- CH03_SEC05_2_LASSO: 10-fold CV over alpha, then debias ---
rng = np.random.default_rng(100)
A = rng.standard_normal((100, 10))
xtrue = np.array([0, 0, 1, 0, 0, 0, -1, 0, 0, 0])
b = A @ xtrue + 2 * rng.standard_normal(100)
alphas = np.logspace(-4, -0.5, 30)
lasso = linear_model.Lasso(tol=1e-12, max_iter=1_000_000)
clf = model_selection.GridSearchCV(lasso, [{"alpha": alphas}], cv=10, refit=False)
clf.fit(A, b)
best = clf.best_params_["alpha"]
fit = linear_model.Lasso(alpha=best, tol=1e-12, max_iter=1_000_000).fit(A, b)
xL1 = fit.coef_
save("lasso_a", A)
save("lasso_b", b)
save("lasso_alphas", alphas)
save("lasso_mean_score", clf.cv_results_["mean_test_score"])
save("lasso_std_score", clf.cv_results_["std_test_score"])
save("lasso_best", [best, fit.intercept_])
save("lasso_coef", xL1)
debiased = np.zeros_like(xL1)
debiased[np.abs(xL1) > 0] = np.linalg.pinv(A[:, np.abs(xL1) > 0]) @ b
save("lasso_debiased", debiased)
save("lasso_l2", np.linalg.pinv(A) @ b)
print(f"LASSO: best alpha {best:.4g}, support {np.flatnonzero(xL1)}")

# --- Faces (allFaces.mat): shared by Sections 3.6-3.8 ---
mat = scipy.io.loadmat(DATA / "allFaces.mat")
faces = mat["faces"].astype(np.float64)
nfaces = mat["nfaces"].reshape(-1).astype(int)
n, m = mat["n"].item(), mat["m"].item()
starts = np.concatenate([[0], np.cumsum(nfaces)])

# --- CH03_SEC06_SparseRepresentation: classify occluded and noisy faces ---
mustache = imread(DATA / "mustache.jpg")
mustache = (np.mean(mustache, -1) / 255).astype(int).T
nTrain, nTest, nPeople = 30, 20, 20
Train = np.zeros((faces.shape[0], nTrain * nPeople))
Test = np.zeros((faces.shape[0], nTest * nPeople))
for k in range(nPeople):
    Train[:, k * nTrain:(k + 1) * nTrain] = faces[:, starts[k]:starts[k] + nTrain]
    Test[:, k * nTest:(k + 1) * nTest] = faces[:, starts[k] + nTrain:starts[k] + nTrain + nTest]


def downsample(v):
    return resize(np.reshape(v, (m, n)), (10, 12), anti_aliasing=True).reshape(120)


Theta = np.stack([downsample(Train[:, k]) for k in range(Train.shape[1])], axis=1)
normTheta = np.linalg.norm(Theta, axis=0)
Theta = Theta / normTheta
rng = np.random.default_rng(7)
x1 = Test[:, 125].copy()
x2 = x1 * mustache.reshape(n * m)
first30 = rng.permutation(n * m)[: int(np.floor(0.3 * n * m))]
x3 = x1.copy()
x3[first30] = (255 * rng.random(first30.shape)).astype(int)
x4 = x1 + 50 * rng.standard_normal(x1.shape)
save("src_theta", Theta)
save("src_mustache", mustache.reshape(n * m))
for k, (xk, eps) in enumerate(zip([x1, x2, x3, x4], [0.01, 500, 1000, 10]), start=1):
    yk = downsample(xk)
    sk = bpdn(Theta, yk, eps)
    err = [np.linalg.norm(xk - Train[:, j * nTrain:(j + 1) * nTrain]
                          @ (sk[j * nTrain:(j + 1) * nTrain] / normTheta[j * nTrain:(j + 1) * nTrain]))
           / np.linalg.norm(xk) for j in range(nPeople)]
    save(f"src_x{k}", xk)
    save(f"src_y{k}", yk)
    save(f"src_s{k}", sk)
    save(f"src_err{k}", err)
    print(f"SRC case {k}: eps {eps}, best class {np.argmin(err)}")

# --- CH03_SEC07_RPCA: first person's 64 faces ---
def shrink(X, tau):
    Y = np.abs(X) - tau
    return np.sign(X) * np.maximum(Y, np.zeros_like(Y))


def SVT(X, tau):
    U, S, VT = np.linalg.svd(X, full_matrices=0)
    return U @ np.diag(shrink(S, tau)) @ VT


def RPCA(X):
    n1, n2 = X.shape
    mu = n1 * n2 / (4 * np.sum(np.abs(X.reshape(-1))))
    lambd = 1 / np.sqrt(np.maximum(n1, n2))
    thresh = 10 ** (-7) * np.linalg.norm(X)
    S = np.zeros_like(X)
    Y = np.zeros_like(X)
    L = np.zeros_like(X)
    count = 0
    while (np.linalg.norm(X - L - S) > thresh) and (count < 1000):
        L = SVT(X - S + (1 / mu) * Y, 1 / mu)
        S = shrink(X - L + (1 / mu) * Y, lambd / mu)
        Y = Y + mu * (X - L - S)
        count += 1
    return L, S, count


X = faces[:, :nfaces[0]]
L, S, count = RPCA(X)
RPCA_COLS = [2, 3, 13, 14, 16, 17, 18, 19, 20, 31, 42]  # the notebook's 1-based inds, minus 1
save("rpca_iterations", [count])
save("rpca_l", L[:, RPCA_COLS])
save("rpca_s", S[:, RPCA_COLS])
print(f"RPCA: {count} iterations")

# --- Section 3.8: QR-pivoted sensors for eigenfaces ---
r = 100
train = faces[:, : starts[20]]
mean = train.mean(axis=1)
U = np.linalg.svd(train - mean[:, None], full_matrices=False)[0][:, :r]
_, _, piv = scipy.linalg.qr(U.T, pivoting=True, mode="economic")
sensors = piv[:r]
test = faces[:, starts[20]]  # first image of person 21, not in the training set
coeffs = np.linalg.pinv(U[sensors, :]) @ (test[sensors] - mean[sensors])
save("sensors_qr", sensors)
save("sensors_recon", mean + U @ coeffs)
print(f"sensors: first pivots {sensors[:8]}")
