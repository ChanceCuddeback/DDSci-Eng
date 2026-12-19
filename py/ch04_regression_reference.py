"""Export reference arrays for the Ch. 4 tests (SciPy, scikit-learn, statsmodels).

Mirrors CH04/CH04_SEC01_LinearRegression, CH04_SEC02_1_GradientDescent,
CH04_SEC07_1_ModelValidation and CH04_SEC07_2_RegressAIC_BIC with fixed seeds,
plus the scikit-learn estimators of CH04_SEC04_1 on well-conditioned data.
Writes output/reference/ch04_*.npy.

Sections 4.3-4.6: the square-root LASSO of CH04_SEC03_1 is solved exactly with
cvxpy (the notebook hands the non-smooth objective to BFGS); ElasticNet and the
polynomial least-squares fits of CH04_SEC04_1 / CH04_SEC06_1 are run on fixed
noise.

CH04_SEC07_2_RegressAIC_BIC no longer runs: it uses `sm` without importing it and
`statsmodels.tsa.arima_model`, which statsmodels removed in 0.13. Its ArmaProcess
call also passes the constant -4 as the lag-0 AR coefficient. Here the book's
process (Eq. 4.48) is simulated directly and AR(1..3) are fitted with AutoReg.
"""
from pathlib import Path

import cvxpy as cp
import numpy as np
import scipy.optimize
from sklearn import linear_model
from sklearn.model_selection import KFold
from statsmodels.tsa.ar_model import AutoReg

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)
arrays = {}

# --- 4.1: line fits in E_inf, E_1, E_2 by fmin from [1, 1] (Code 4.1) -------------
def fit1(x0, t):
    x, y = t
    return np.max(np.abs(x0[0] * x + x0[1] - y))


def fit2(x0, t):
    x, y = t
    return np.sum(np.abs(x0[0] * x + x0[1] - y))


def fit3(x0, t):
    x, y = t
    return np.sum(np.power(np.abs(x0[0] * x + x0[1] - y), 2))


x = np.arange(1, 11)
for name, y in [
    ("outlier", np.array([0.2, 0.5, 0.3, 3.5, 1.0, 1.5, 1.8, 2.0, 2.3, 2.2])),
    ("clean", np.array([0.2, 0.5, 0.3, 0.7, 1.0, 1.5, 1.8, 2.0, 2.3, 2.2])),
]:
    rows = []
    for fit in (fit1, fit2, fit3):
        p, fval, it, fcalls, _ = scipy.optimize.fmin(
            fit, np.array([1, 1]), args=((x, y),), full_output=True, disp=False
        )
        rows.append([p[0], p[1], fval, it, fcalls])
    arrays[f"ch04_linefit_{name}"] = np.array(rows)

# Nelder-Mead on Rosenbrock with fmin's defaults: same iterates, same counts.
p, fval, it, fcalls, _ = scipy.optimize.fmin(
    scipy.optimize.rosen, [-1.2, 1.0], full_output=True, disp=False
)
arrays["ch04_nm_rosen"] = np.array([p[0], p[1], fval, it, fcalls])

# --- 4.2: steepest descent on x^2 + 3y^2 with the closed-form step ---------------
xs, ys, fs = [3.0], [2.0], [3.0**2 + 3 * 2.0**2]
for j in range(9):
    Del = (xs[j] ** 2 + 9 * ys[j] ** 2) / (2 * xs[j] ** 2 + 54 * ys[j] ** 2)
    xs.append((1 - 2 * Del) * xs[j])
    ys.append((1 - 6 * Del) * ys[j])
    fs.append(xs[-1] ** 2 + 3 * ys[-1] ** 2)
    if abs(fs[-1] - fs[-2]) < 1e-6:
        break
arrays["ch04_gd_quadratic"] = np.column_stack((xs, ys, fs))

# --- 4.4: ridge and Huber (scikit-learn) on a well-conditioned problem ------------
rng = np.random.default_rng(4)
A = rng.standard_normal((80, 4))
b = A @ np.array([2.0, -1.0, 0.5, 0.0]) + 1.5 + 0.3 * rng.standard_normal(80)
b[[5, 30, 61]] += [15.0, -12.0, 20.0]  # gross outliers
arrays["ch04_robust_A"] = A
arrays["ch04_robust_b"] = b
ridge = linear_model.Ridge(alpha=3.0).fit(A, b)
arrays["ch04_ridge"] = np.r_[ridge.coef_, ridge.intercept_]
huber = linear_model.HuberRegressor(max_iter=100000, tol=1e-12).fit(A, b)
arrays["ch04_huber"] = np.r_[huber.coef_, huber.intercept_, huber.scale_]

# Ridge on the book's degree-19 polynomial library (badly conditioned).
xp = np.linspace(0, 4, 100)
phi = np.column_stack([np.power(xp, j) for j in range(20)])
fp = np.power(xp, 2) + 0.2 * np.random.default_rng(5).standard_normal(100)
arrays["ch04_poly_f"] = fp
ridge = linear_model.Ridge(alpha=1.0).fit(phi, fp)
arrays["ch04_ridge_poly_pred"] = ridge.predict(phi)

# --- 4.6: KFold indices --------------------------------------------------------
arrays["ch04_kfold_test"] = np.concatenate(
    [test for _, test in KFold(5).split(np.zeros(23))]
).astype(float)

# --- 4.7: KL divergence of histogram densities (CH04_SEC07_1) --------------------
rng = np.random.default_rng(7)
n = 10000
x1 = rng.standard_normal(n)
x2 = 0.8 * rng.standard_normal(n) + 1
x3 = 0.5 * rng.standard_normal(n) - 1
x4 = 0.7 * rng.standard_normal(n) - 3
x5 = 5.0 * rng.random(n) - 0.5
xk = np.arange(-6, 6.01, 0.01)
edges = np.arange(-6.005, 6.01, 0.01)
f = np.histogram(x1, bins=edges)[0] + 0.01
g1 = np.histogram(x2, bins=edges)[0] + 0.01
g2 = np.histogram(x3, bins=edges)[0] + 0.3 * np.histogram(x4, bins=edges)[0] + 0.01
g3 = np.histogram(x5, bins=edges)[0] + 0.01
f, g1, g2, g3 = (v / np.trapezoid(v, xk) for v in (f, g1, g2, g3))
arrays["ch04_kl_samples"] = np.column_stack((x1, x2, x3, x4, x5))
arrays["ch04_kl_x"] = xk
arrays["ch04_kl_edges"] = edges
arrays["ch04_kl_densities"] = np.column_stack((f, g1, g2, g3))
arrays["ch04_kl"] = np.array(
    [np.trapezoid(f * np.log(f / g), xk) for g in (g1, g2, g3)]
)

# --- 4.7: AIC/BIC for AR(1..3) fits to the process of Eq. 4.48 --------------------
rng = np.random.default_rng(123)
T, burn = 100, 200
y = np.zeros(T + burn)
e = np.sqrt(2) * rng.standard_normal(T + burn)
for t in range(2, T + burn):
    y[t] = -4 + 0.2 * y[t - 1] + 0.5 * y[t - 2] + e[t]
y = y[burn:]
arrays["ch04_ar_y"] = y
rows = []
for p in (1, 2, 3):
    res = AutoReg(y, p, trend="c", hold_back=3).fit()
    k = p + 2
    rows.append(
        np.r_[res.params, np.zeros(3 - p), res.sigma2, res.llf,
              2 * k - 2 * res.llf, k * np.log(res.nobs) - 2 * res.llf]
    )
arrays["ch04_ar_fits"] = np.array(rows)  # [c, phi1..3, sigma2, llf, aic, bic]
print("AR(1..3) on Eq. 4.48, T = 100:")
print("  AIC", arrays["ch04_ar_fits"][:, -2])
print("  BIC", arrays["ch04_ar_fits"][:, -1])

# --- 4.3: square-root LASSO, min ||Ax - b||_2 + lam ||x||_1 (Code 4.6) -------------
rng = np.random.default_rng(43)
A = rng.random((500, 100))
b = rng.random(500)
arrays["ch04_sqrt_A"] = A
arrays["ch04_sqrt_b"] = b
xs = []
for lam in (0.1, 0.5):
    x = cp.Variable(100)
    cp.Problem(cp.Minimize(cp.norm(A @ x - b, 2) + lam * cp.norm(x, 1))).solve(
        solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12
    )
    xs.append(x.value)
arrays["ch04_sqrt_x"] = np.column_stack(xs)
arrays["ch04_sqrt_obj"] = np.array(
    [np.linalg.norm(A @ x - b) + lam * np.abs(x).sum() for x, lam in zip(xs, (0.1, 0.5))]
)

# --- 4.4: ElasticNet (scikit-learn) ---------------------------------------------
rng = np.random.default_rng(44)
A = rng.standard_normal((60, 8))
b = A @ np.array([1.0, 0, 0, -2.0, 0, 0.5, 0, 0]) + 0.7 + 0.2 * rng.standard_normal(60)
arrays["ch04_enet_A"] = A
arrays["ch04_enet_b"] = b
rows = []
for alpha, ratio in [(0.1, 0.5), (0.05, 0.1), (0.2, 0.9)]:
    m = linear_model.ElasticNet(alpha=alpha, l1_ratio=ratio, tol=1e-12, max_iter=10**6).fit(A, b)
    rows.append(np.r_[m.coef_, m.intercept_])
arrays["ch04_enet"] = np.array(rows)

# The book's regressions on the degree-19 library: fitted values (coefficients are
# ill-determined: pinv cut-offs differ between NumPy and MATLAB).
xp = np.linspace(0, 4, 100)
phi = np.column_stack([np.power(xp, j) for j in range(20)])
fn = np.power(xp, 2) + 0.2 * np.random.default_rng(45).standard_normal(100)
arrays["ch04_cmp_f"] = fn
# MATLAB's pinv cut-off, max(m, n) * eps * s_max (NumPy's default rcond=1e-15 keeps
# more singular values of this badly conditioned library; the fit moves by ~1%).
arrays["ch04_cmp_pinv_fit"] = phi @ (np.linalg.pinv(phi, rcond=100 * np.finfo(float).eps) @ fn)
arrays["ch04_cmp_lstsq_fit"] = phi @ np.linalg.lstsq(phi, fn, rcond=None)[0]
en = linear_model.ElasticNet(alpha=1.0, l1_ratio=0.1, max_iter=10**6, tol=1e-12).fit(phi, fn)
arrays["ch04_cmp_enet_fit"] = en.predict(phi)

for name, arr in arrays.items():
    np.save(OUT / f"{name}.npy", np.asarray(arr, dtype=np.float64))
print(f"wrote {len(arrays)} arrays to {OUT}")
