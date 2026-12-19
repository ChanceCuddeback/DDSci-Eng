"""Export reference arrays for the Ch. 9 tests (python-control + SLICOT).

Mirrors CH09/CH09_SEC02_*.ipynb and CH09_SEC03_ERA_OKID.ipynb on the book's
test system (DATA/testSys_ABCD.mat). Writes output/reference/ch09_*.npy.

Impulse responses are compared rather than reduced (A, B, C) matrices, since a
balanced realization is unique only up to the signs of its states.

Also reports two problems with the notebooks:
* `control.balred` hard-codes continuous time (`dico = 'C'` in python-control
  0.10), so on this discrete system it keeps the 45 states with Re z > 0 as
  "unstable" and returns an order-45 model instead of an order-10 balanced
  truncation. Here SLICOT's AB09AD is called directly with `dico = 'D'`.
* The OKID Markov-parameter recovery loop runs `for i in range(k-1)` where
  Eq. 9.55 (and the book's MATLAB) needs `range(k)`.
"""
import warnings
from pathlib import Path

import control as ct
import numpy as np
from slycot import ab09ad
from scipy import io
from scipy.linalg import fractional_matrix_power, solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)
arrays = {}

# Code 9.1: the 2-state example.
sys2 = ct.ss([[-0.75, 1], [-0.3, -0.75]], [[2], [1]], [[1, 2]], 0)
arrays["ch09_hsv_2state"] = np.real(ct.hsvd(sys2))

# The book's 100-state discrete test system (dt = 1).
mat = io.loadmat(ROOT / "reference" / "databook_python" / "DATA" / "testSys_ABCD.mat")
A, B, C, D = mat["A"], mat["B"], mat["C"], mat["D"]
sysFull = ct.ss(A, B, C, D, 1)
n, q, p, r = A.shape[0], B.shape[1], C.shape[0], 10
# python-control's hsvd is continuous-time only: use SciPy's discrete Lyapunov
# solver and the eigenvalues of Wc Wo instead (an independent method).
Wc = solve_discrete_lyapunov(A, B @ B.T)
Wo = solve_discrete_lyapunov(A.T, C.T @ C)
arrays["ch09_hsv_testsys"] = np.sqrt(np.sort(np.abs(np.linalg.eigvals(Wc @ Wo)))[::-1])


def markov(sys, steps):
    """[D, CB, CAB, ...] stacked as steps x p x q."""
    out = [np.atleast_2d(sys.D)]
    x = sys.B
    for _ in range(1, steps):
        out.append(sys.C @ x)
        x = sys.A @ x
    return np.array(out)


def save_markov(name, h):
    # Flatten to (steps, p*q) with column index i*q + j for entry (i, j).
    arrays[name] = h.reshape(h.shape[0], -1)


save_markov("ch09_markov_full", markov(sysFull, 60))
# Discrete balanced truncation (square-root method) straight from SLICOT.
nr, Ar, Br, Cr, hsv_slicot = ab09ad("D", "B", "N", n, q, p, A, B, C, nr=r, tol=0.0)
assert nr == r
save_markov("ch09_markov_bt", markov(ct.ss(Ar, Br, Cr, D, 1), 60))
arrays["ch09_hsv_slicot"] = hsv_slicot
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # SLICOT's note that it raised the order
    order = ct.balred(sysFull, r).nstates
print(f"ct.balred on the discrete system returns order {order} (asked for {r})")

# BPOD exactly as in the notebook: 5r + 1 direct and adjoint snapshots.
steps = 5 * r + 1
Xd = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(steps)])
Xa = np.hstack([np.linalg.matrix_power(A.T, k) @ C.T for k in range(steps)])
U, S, VT = np.linalg.svd(Xa.T @ Xd)
Sr = np.diag(S[:r] ** -0.5)
Psi = Xd @ VT.T[:, :r] @ Sr
Phi = Xa @ U[:, :r] @ Sr
sysBPOD = ct.ss(Phi.T @ A @ Psi, Phi.T @ B, C @ Psi, D, 1)
save_markov("ch09_markov_bpod", markov(sysBPOD, 60))
arrays["ch09_bpod_hsv"] = S


def era(H, mco, r):
    """The notebook's ERA, with H given as steps x p x q."""
    Y = H[1:]
    Hk = np.block([[Y[i + j] for j in range(mco)] for i in range(mco)])
    H2 = np.block([[Y[i + j + 1] for j in range(mco)] for i in range(mco)])
    U, S, VT = np.linalg.svd(Hk, full_matrices=False)
    Si = fractional_matrix_power(np.diag(S[:r]), -0.5)
    Ar = Si @ U[:, :r].T @ H2 @ VT.T[:, :r] @ Si
    Br = Si @ U[:, :r].T @ Hk[:, :q]
    Cr = Hk[:p, :] @ VT.T[:, :r] @ Si
    return ct.ss(Ar, Br, Cr, H[0], 1), S


h = markov(sysFull, 5 * r + 2)
sysERA, hsv_era = era(h, (len(h) - 1) // 2, r)
save_markov("ch09_markov_era", markov(sysERA, 60))
arrays["ch09_era_hsv"] = hsv_era


def okid(y, u, l, fixed=True):
    """The notebook's OKID; fixed=False reproduces its loop bound."""
    P, M = y.shape
    Q = u.shape[0]
    V = np.zeros((Q + (Q + P) * l, M))
    V[:Q] = u
    for i in range(1, l + 1):
        for j in range(M - i):
            V[Q + (i - 1) * (Q + P):Q + i * (Q + P), i + j] = np.concatenate((u[:, j], y[:, j]))
    Ybar = y @ np.linalg.pinv(V, rcond=1e-3)
    Dh = Ybar[:, :Q]
    Y1 = [Ybar[:, Q + (Q + P) * i:Q + (Q + P) * i + Q] for i in range(l)]
    Y2 = [Ybar[:, Q + (Q + P) * i + Q:Q + (Q + P) * (i + 1)] for i in range(l)]
    Y = []
    for k in range(l):
        yk = Y1[k] + Y2[k] @ Dh
        for i in range(k if fixed else k - 1):
            yk = yk + Y2[i] @ Y[k - i - 1]
        Y.append(yk)
    return np.array([Dh] + Y)


rng = np.random.default_rng(9)
u = rng.standard_normal((q, 200))
y = ct.forced_response(sysFull, U=u).outputs
arrays["ch09_okid_u"] = u
arrays["ch09_okid_y"] = y
h_okid = okid(y, u, 5 * r)
save_markov("ch09_markov_okid", h_okid)

truth = markov(sysFull, 5 * r + 1)
rel = lambda est: np.linalg.norm(est - truth) / np.linalg.norm(truth)
print(f"OKID relative error: Eq. 9.55 {rel(h_okid):.2e}, notebook loop {rel(okid(y, u, 5 * r, False)):.2e}")

for name, arr in arrays.items():
    np.save(OUT / f"{name}.npy", np.asfortranarray(np.atleast_1d(arr).astype(np.float64)))
hsv = arrays["ch09_hsv_testsys"]
print("2-state HSVs", np.round(arrays["ch09_hsv_2state"], 4))
print(f"testSys: {len(hsv)} HSVs, first {r} hold {100 * hsv[:r].sum() / hsv.sum():.1f}% of the total")
