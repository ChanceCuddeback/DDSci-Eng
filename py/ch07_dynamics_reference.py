"""Export reference arrays for the Ch. 7 tests (NumPy/SciPy, as in the notebooks).

Mirrors CH07/CH07_SEC02_DMD_Cylinder, CH07_SEC03_SINDY_Lorenz and
CH07_SEC05_HAVOK_Lorenz. The Lorenz trajectories are exported too, so the Rust
side fits SINDy and HAVOK to exactly the notebooks' data (chaos makes any two
integrators drift apart after a few tens of time units).

Writes output/reference/ch07_*.npy.

Quantities that depend on arbitrary choices are exported in invariant form:
DMD eigenvectors have arbitrary scale and phase, so the scaled modes Phi_j b_j are
exported; SVD columns have arbitrary signs, so the first row of the HAVOK delay
coordinates is exported to align them.
"""
from pathlib import Path

import numpy as np
from scipy import integrate, io

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "reference" / "databook_python" / "DATA"
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)
arrays = {}


def lorenz_deriv(x_y_z, t0, sigma=10.0, beta=8 / 3, rho=28.0):
    x, y, z = x_y_z
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


# --- 7.2: exact DMD of the cylinder wake, rank 21 (notebook DMD function) --------
def DMD(X, Xprime, r):
    U, Sigma, VT = np.linalg.svd(X, full_matrices=0)
    Ur = U[:, :r]
    Sigmar = np.diag(Sigma[:r])
    VTr = VT[:r, :]
    Atilde = np.linalg.solve(Sigmar.T, (Ur.T @ Xprime @ VTr.T).T).T
    Lambda, W = np.linalg.eig(Atilde)
    Lambda = np.diag(Lambda)
    Phi = Xprime @ np.linalg.solve(Sigmar.T, VTr).T @ W
    alpha1 = Sigmar @ VTr[:, 0]
    b = np.linalg.solve(W @ Lambda, alpha1)
    return Phi, Lambda, b


X = io.loadmat(DATA / "VORTALL.mat")["VORTALL"]
Phi, Lambda, b = DMD(X[:, :-1], X[:, 1:], 21)
lam = np.diag(Lambda)
order = np.lexsort((lam.imag, lam.real))  # sort by real part, then imaginary
lam, b, Phi = lam[order], b[order], Phi[:, order]
arrays["ch07_dmd_eigs"] = np.column_stack([lam.real, lam.imag])
scaled = Phi[::97, :] * b  # every 97th grid point, scaled by the amplitudes
arrays["ch07_dmd_scaled_re"] = scaled.real
arrays["ch07_dmd_scaled_im"] = scaled.imag
arrays["ch07_dmd_sv"] = np.linalg.svd(X[:, :-1], compute_uv=False)

# --- 7.3: SINDy on Lorenz (Codes 7.1-7.2) ---------------------------------------
dt = 0.01
t = np.arange(dt, 50 + dt, dt)
x = integrate.odeint(lorenz_deriv, (-8, 8, 27), t, rtol=1e-12, atol=1e-12 * np.ones(3))


def poolData(yin, nVars, polyorder):
    n = yin.shape[0]
    yout = np.ones((n, 1))
    for i in range(nVars):
        yout = np.append(yout, yin[:, i].reshape((n, 1)), axis=1)
    if polyorder >= 2:
        for i in range(nVars):
            for j in range(i, nVars):
                yout = np.append(yout, (yin[:, i] * yin[:, j]).reshape((n, 1)), axis=1)
    if polyorder >= 3:
        for i in range(nVars):
            for j in range(i, nVars):
                for k in range(j, nVars):
                    yout = np.append(yout, (yin[:, i] * yin[:, j] * yin[:, k]).reshape((n, 1)), axis=1)
    return yout


def sparsifyDynamics(Theta, dXdt, lamb, n):
    Xi = np.linalg.lstsq(Theta, dXdt, rcond=None)[0]
    for k in range(10):
        smallinds = np.abs(Xi) < lamb
        Xi[smallinds] = 0
        for ind in range(n):
            biginds = smallinds[:, ind] == 0
            Xi[biginds, ind] = np.linalg.lstsq(Theta[:, biginds], dXdt[:, ind], rcond=None)[0]
    return Xi


dx = np.array([lorenz_deriv(xj, 0) for xj in x])
arrays["ch07_sindy_x"] = x
arrays["ch07_sindy_theta"] = poolData(x[:5], 3, 3)
arrays["ch07_sindy_xi"] = sparsifyDynamics(poolData(x, 3, 3), dx, 0.025, 3)

# --- 7.5: HAVOK on Lorenz x(t) (Code 7.3: dt = 0.01, 10 delays, rank 10) -------
t = np.arange(0, 50 + dt, dt)
x = integrate.odeint(lorenz_deriv, (-8, 8, 27), t, rtol=1e-12, atol=1e-12 * np.ones(3))
stackmax, r = 10, 10
H = np.zeros((stackmax, x.shape[0] - stackmax))
for k in range(stackmax):
    H[k, :] = x[k:-(stackmax - k), 0]
U, S, VT = np.linalg.svd(H, full_matrices=0)
V = VT.T
dV = (1 / (12 * dt)) * (-V[4:, :] + 8 * V[3:-1, :] - 8 * V[1:-3, :] + V[:-4, :])
V = V[2:-2]
Xi = np.linalg.lstsq(V, dV, rcond=None)[0]
arrays["ch07_havok_x"] = x[:, 0]
arrays["ch07_havok_a"] = Xi[: (r - 1), : (r - 1)].T
arrays["ch07_havok_b"] = Xi[-1, : (r - 1)].T
arrays["ch07_havok_v0"] = V[0, :r]
arrays["ch07_havok_sv"] = S

for name, arr in arrays.items():
    np.save(OUT / f"{name}.npy", np.asarray(arr, dtype=np.float64))
print(f"wrote {len(arrays)} arrays to {OUT}")
