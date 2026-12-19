"""Export reference arrays for the Ch. 12 tests (gappy POD, sensor placement, DEIM).

Mirrors CH12_SEC01_1_GAPPY ... CH12_SEC06_2_DEIM with fixed inputs instead of random
draws, and writes output/reference/ch12_*.npy.

Differences from the notebooks, all deliberate:

* Greedy placement (CH12_SEC03 / SEC04) loops over every free grid point. The
  notebook and the book's Code 12.5 loop over `n - jsense - 1` (MATLAB:
  `n - jsense`) candidates, so the last free point is never tried. The notebook's
  version is also run and its sensors printed for comparison.
* The NLS reference is integrated with DOP853 at rtol = atol = 1e-11 instead of
  `odeint` at its default tolerance (rtol ~ 1.5e-8), so it can check the Rust
  integrator to ~1e-8.
* The DEIM ROM uses the conjugate transpose `Psi.conj().T`, as MATLAB's `Psi'` in
  Codes 12.12, 12.15 and 12.16 does. The notebook uses `Psi.T`, which is a
  different projection for complex modes; it only works because LAPACK returns
  nearly real modes for this data (|Im Psi| < 0.007). Both are run and their
  errors printed.
"""
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import qr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)
arrays = {}

# --- 12.1: harmonic oscillator modes (Code 12.1) ------------------------------------
L = 10
x2 = np.arange(-L, L, 0.1)
n = len(x2)
k = n * (2 * np.pi / (2 * L)) * np.fft.fftfreq(n)
ye = np.exp(-x2**2)
ye2 = np.exp(x2**2 / 2)
y = np.zeros((n, 10))
for jj in range(10):
    yd = np.real(np.fft.ifft(((1j) * k) ** jj * np.fft.fft(ye)))
    # np.math (used by the notebook) was removed in NumPy 2.0.
    y[:, jj] = (-1) ** jj * (2**jj * math.factorial(jj) * np.sqrt(np.pi)) ** -0.5 * ye2 * yd
x = x2[n // 2 - 40: n // 2 + 41]
yharm = y[n // 2 - 40: n // 2 + 41, :]
n = len(x)
f = np.exp(-(x - 0.5) ** 2) + 3 * np.exp(-2 * (x + 1.5) ** 2)
arrays["ch12_x"] = x
arrays["ch12_yharm"] = yharm
arrays["ch12_f"] = f


def gappy(P):
    """M, reconstruction, error and cond for a 0/1 mask P (Code 12.3)."""
    M2 = np.zeros((10, 10))
    for jj in range(10):
        for kk in range(jj + 1):
            a = np.trapezoid(P * yharm[:, jj] * yharm[:, kk], x)
            M2[jj, kk] = a
            M2[kk, jj] = a
    ftild = np.array([np.trapezoid(P * f * yharm[:, jj], x) for jj in range(10)])
    atild = np.linalg.solve(M2, ftild)
    f2 = yharm @ atild
    return M2, f2, np.linalg.norm(f2 - f), np.linalg.cond(M2)


# Full measurements (Code 12.2) and three fixed masks standing in for rand(n,1) > 0.8.
masks = np.zeros((n, 4))
masks[:, 0] = 1
rng = np.random.default_rng(12)
for j in range(1, 4):
    masks[:, j] = rng.random(n) > 0.8
arrays["ch12_masks"] = masks
recon = np.zeros((n, 4))
errs = np.zeros(4)
conds = np.zeros(4)
Ms = np.zeros((10, 10 * 4))
for j in range(4):
    M2, f2, e, c = gappy(masks[:, j])
    recon[:, j], errs[j], conds[j] = f2, e, c
    Ms[:, 10 * j: 10 * j + 10] = M2
arrays["ch12_gappy_recon"] = recon
arrays["ch12_gappy_err"] = errs
arrays["ch12_gappy_cond"] = conds
arrays["ch12_gappy_M"] = Ms
print("gappy cond", conds, "err", errs)


# --- 12.3: greedy placement (Code 12.5) ---------------------------------------------
def greedy(nsens, score, better, all_candidates=True):
    ns = []
    best_scores, errs = [], []
    for jsense in range(nsens):
        free = [i for i in range(n) if i not in ns]
        if not all_candidates:
            free = free[: n - jsense - 1]  # the notebook's loop bound
        sc = []
        for i in free:
            P = np.zeros(n)
            P[ns] = 1
            P[i] = 1
            M2 = gappy_M(P)
            sc.append(score(M2))
        sc = np.array(sc)
        j = int(np.argmin(sc)) if better == "min" else int(np.argmax(sc))
        ns.append(free[j])
        best_scores.append(sc[j])
        P = np.zeros(n)
        P[ns] = 1
        errs.append(gappy(P)[2])
    return np.array(ns), np.array(best_scores), np.array(errs)


def gappy_M(P):
    M2 = np.zeros((10, 10))
    for jj in range(10):
        for kk in range(jj + 1):
            a = np.trapezoid(P * yharm[:, jj] * yharm[:, kk], x)
            M2[jj, kk] = a
            M2[kk, jj] = a
    return M2


proxy = lambda M: 2 * np.sum(np.diag(M)) - np.sum(M)
ns1, k1, e1 = greedy(20, np.linalg.cond, "min")
ns1_nb, _, _ = greedy(20, np.linalg.cond, "min", all_candidates=False)
print("min-cond sensors (1-based)", ns1 + 1)
print("  notebook loop bound     ", ns1_nb + 1)
print("  log cond", np.log(k1))
ns2, k2, e2 = greedy(60, proxy, "max")
print("proxy sensors (1-based)", ns2[:8] + 1)
arrays["ch12_cond_sensors"] = ns1.astype(float)
arrays["ch12_cond_scores"] = k1
arrays["ch12_cond_err"] = e1
arrays["ch12_proxy_sensors"] = ns2.astype(float)
arrays["ch12_proxy_scores"] = k2
arrays["ch12_proxy_err"] = e2

# --- 12.4: maximal variance (Codes 12.6-12.8) ---------------------------------------
nsmax = [int(np.argmax(yharm[:, j])) for j in range(10)]
nsmin = [int(np.argmin(yharm[:, j])) for j in range(1, 10)]
nmax, nmin = [], []
for jj in range(10):
    for kk in range(1, n - 1):
        if yharm[kk, jj] > yharm[kk - 1, jj] and yharm[kk, jj] > yharm[kk + 1, jj]:
            nmax.append(kk)
        if yharm[kk, jj] < yharm[kk - 1, jj] and yharm[kk, jj] < yharm[kk + 1, jj]:
            nmin.append(kk)
pool = np.array(nmax + nmin)
print("extrema pool size", len(pool), "distinct", len(set(pool)))
arrays["ch12_var_max"] = np.array(nsmax, dtype=float)
arrays["ch12_var_min"] = np.array(nsmin, dtype=float)
arrays["ch12_var_pool"] = pool.astype(float)
var_stats = []
for ns in (nsmax, nsmax + nsmin, list(pool)):
    P = np.zeros(n)
    P[ns] = 1
    _, _, e, c = gappy(P)
    var_stats += [e, c]
arrays["ch12_var_stats"] = np.array(var_stats)
print("variance (E, cond) for max / max+min / all extrema", var_stats)

# --- 12.6: DEIM on NLS (Codes 12.10-12.19) ------------------------------------------
Ln, nn = 40, 256
xn = np.linspace(-Ln / 2, Ln / 2, nn + 1)[:nn]
kn = nn * (2 * np.pi / Ln) * np.fft.fftfreq(nn)
t = np.linspace(0, 2 * np.pi, 61)


def nls_rhs(_t, s):
    ut = s[:nn] + 1j * s[nn:]
    u = np.fft.ifft(ut)
    rhs = -0.5j * kn**2 * ut + 1j * np.fft.fft(np.abs(u) ** 2 * u)
    return np.concatenate((rhs.real, rhs.imag))


u0 = 2 / np.cosh(xn)
ut0 = np.fft.fft(u0)
sol = solve_ivp(nls_rhs, (0, t[-1]), np.concatenate((ut0.real, ut0.imag)), t_eval=t,
                method="DOP853", rtol=1e-11, atol=1e-11)
utsol = sol.y[:nn].T + 1j * sol.y[nn:].T
usol = np.array([np.fft.ifft(row) for row in utsol])
X = usol.T
arrays["ch12_nls_re"] = X.real
arrays["ch12_nls_im"] = X.imag

U, S, _ = np.linalg.svd(X, full_matrices=False)
r = 3
Psi = U[:, :r]
NL = 1j * np.abs(X) ** 2 * X
XI, S_NL, _ = np.linalg.svd(NL, full_matrices=False)
arrays["ch12_nls_sv"] = S
arrays["ch12_nls_nl_sv"] = S_NL

nmax = np.argmax(np.abs(XI[:, 0]))
idx = [nmax]
for jj in range(1, r):
    XI_m = XI[:, :jj]
    c = np.linalg.solve(XI_m[idx, :], XI[idx, jj])
    res = XI[:, jj] - XI_m @ c
    idx.append(int(np.argmax(np.abs(res))))
idx = np.array(idx)
_, _, piv = qr(NL.T, pivoting=True)
_, _, piv_basis = qr(XI[:, :r].T, pivoting=True)
print("DEIM indices", idx, "x =", xn[idx])
print("QDEIM pivots of NL.T", piv[:r], "of XI_r.T", piv_basis[:r])
arrays["ch12_deim_idx"] = idx.astype(float)
arrays["ch12_qdeim_nl_idx"] = piv[:r].astype(float)
arrays["ch12_qdeim_xi_idx"] = piv_basis[:r].astype(float)


def rom(Ph):
    """DEIM ROM with test basis Ph (r x n): Ph = Psi^H (book) or Psi^T (notebook)."""
    XI_m = XI[:, :r]
    P_NL = Ph @ (XI_m @ np.linalg.inv(XI_m[idx, :]))
    P_Psi = Psi[idx, :]
    Lxx = np.array([np.fft.ifft(-kn**2 * np.fft.fft(Psi[:, j])) for j in range(r)]).T
    Lr = 0.5j * Ph @ Lxx
    a0 = Ph @ u0

    def rhs(_t, s):
        a = s[:r] + 1j * s[r:]
        N = P_Psi @ a
        d = Lr @ a + 1j * P_NL @ (np.abs(N) ** 2 * N)
        return np.concatenate((d.real, d.imag))

    s = solve_ivp(rhs, (0, t[-1]), np.concatenate((a0.real, a0.imag)), t_eval=t,
                  method="DOP853", rtol=1e-11, atol=1e-11)
    a = s.y[:r].T + 1j * s.y[r:].T
    return Psi @ a.T


Xt = rom(Psi.conj().T)
Xt_nb = rom(Psi.T)
relerr = lambda A: np.linalg.norm(A - X) / np.linalg.norm(X)
relerr_abs = lambda A: np.linalg.norm(np.abs(A) - np.abs(X)) / np.linalg.norm(X)
print("DEIM ROM relative error of u (of |u|): Psi^H %.3e (%.3e), notebook Psi^T %.3e (%.3e)"
      % (relerr(Xt), relerr_abs(Xt), relerr(Xt_nb), relerr_abs(Xt_nb)))
arrays["ch12_rom_re"] = Xt.real
arrays["ch12_rom_im"] = Xt.imag

for name, a in arrays.items():
    np.save(OUT / f"{name}.npy", np.asarray(a, dtype=float))
print(f"wrote {len(arrays)} arrays to {OUT}")
