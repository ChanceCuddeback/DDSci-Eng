"""Export reference arrays for the Ch. 11 (1st edition, reduced-order models) tests.

Mirrors CH11_SEC01_1_Fig11p1, CH11_SEC02_1_HarmonicOscillator,
CH11_SEC03_1_NonlinearSchrodinger and CH11_SEC05_1_Invariance, with these changes:

* odeint runs with rtol = atol = 1e-10 (the notebooks use the defaults, ~1.5e-8),
  so the references are accurate enough to test the Rust solver against.
* The harmonic oscillator is sampled at the book's t = 0:0.2:20 (101 snapshots);
  the notebook's np.arange(0, 20, .2) stops at 19.8.
* Fig. 11.1 uses a symmetric truncation |k| <= K (2K + 1 modes). The notebook's
  version is also computed and printed, to document its off-by-one labels.
* The POD-Galerkin ROM of the N = 2 soliton (Eq. 11.43, general complex form),
  which the notebook does not implement, is integrated with odeint.

Writes output/reference/ch11_*.npy.
"""
from pathlib import Path

import numpy as np
from scipy import integrate

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)
arrays = {}
TOL = dict(rtol=1e-10, atol=1e-10, mxstep=10**6)

# --- 11.1: Fourier truncation of Gaussians (Fig. 11.1) ------------------------------
L, n = 20, 80
x = np.linspace(-L / 2, L / 2, n + 1)[:n]
gauss = [np.exp(-s * x**2) for s in (10.0, 0.1, 1.0)]
freq = np.abs(np.fft.fftfreq(n, 1.0 / n))
err = np.zeros((19, 3))
for kmax in range(1, 20):
    for c, u in enumerate(gauss):
        ut = np.fft.fft(u)
        ut[freq > kmax] = 0
        err[kmax - 1, c] = np.linalg.norm(u - np.real(np.fft.ifft(ut)))
arrays["ch11_fourier_err"] = err

# The notebook's loop, for the record: label erx[j] = 2(j+1)+1 but 2j modes kept.
u = gauss[2]
uts = np.fft.fftshift(np.fft.fft(u))
ut21 = np.zeros(n, dtype=complex)
nb_err, nb_modes = [], []
for j in range(19):
    for jj in range(j):
        ut21[n // 2 - 1 - jj : n // 2 + 1 + jj] = uts[n // 2 - 1 - jj : n // 2 + 1 + jj]
    nb_err.append(np.linalg.norm(u - np.fft.ifft(np.fft.fftshift(ut21))))
    nb_modes.append(int(np.count_nonzero(ut21)))
print("notebook Fig 11.1 (sigma=1): label 2(j+1)+1 vs modes actually kept:")
print("  labels:", [2 * (j + 1) + 1 for j in range(6)], "kept:", nb_modes[:6])
print("  notebook error at label 3:", nb_err[0], "(= ||u||:", np.linalg.norm(u), ")")


# --- 11.2: harmonic oscillator (Codes 11.1-11.2) ------------------------------------
def solve_split(rhs, u0, t, n):
    ut = np.fft.fft(u0)
    y = integrate.odeint(rhs, np.concatenate((ut.real, ut.imag)), t, **TOL)
    uts = y[:, :n] + 1j * y[:, n:]
    return np.array([np.fft.ifft(row) for row in uts]).T  # n x m, states as columns


L, n = 30, 512
x = np.linspace(-L / 2, L / 2, n + 1)[:n]
k = n * (2 * np.pi / L) * np.fft.fftfreq(n)
V = x**2
t = np.linspace(0, 20, 101)


def harm_rhs(y, t):
    ut = y[:n] + 1j * y[n:]
    u = np.fft.ifft(ut)
    rhs = -0.5j * k**2 * ut - 0.5j * np.fft.fft(V * u)
    return np.concatenate((rhs.real, rhs.imag))


for x0, name in [(0.0, "0"), (1.0, "1")]:
    usol = solve_split(harm_rhs, np.exp(-0.2 * (x - x0) ** 2), t, n)
    arrays[f"ch11_ho_s{name}"] = np.linalg.svd(usol, compute_uv=False)
    arrays[f"ch11_ho_abs{name}"] = np.abs(usol)
    print(f"harmonic oscillator x0={x0}: sigma[:6] =", arrays[f"ch11_ho_s{name}"][:6])

h = np.array([np.ones_like(x), 2 * x, 4 * x**2 - 2, 8 * x**3 - 12 * x, 16 * x**4 - 48 * x**2 + 12])
fact = [1, 1, 2, 6, 24]
# The notebook writes h[2] = 4 x^2 (missing the -2 of H_2); the Hermite polynomial
# is 4x^2 - 2. See the README errata.
arrays["ch11_gauss_hermite"] = np.array(
    [np.exp(-x**2 / 2) * h[j] / np.sqrt(fact[j] * 2**j * np.sqrt(np.pi)) for j in range(5)]
).T
nb2 = np.exp(-x**2 / 2) * 4 * x**2
nb2 /= np.linalg.norm(nb2)
phi0 = arrays["ch11_gauss_hermite"][:, 0] / np.linalg.norm(arrays["ch11_gauss_hermite"][:, 0])
print("notebook's 'H_2' = 4x^2: overlap with the ground state =", nb2 @ phi0, "(should be 0)")

# --- 11.3: NLS solitons (Codes 11.3-11.4) -------------------------------------------
L, n = 40, 512
x = np.linspace(-L / 2, L / 2, n + 1)[:n]
k = n * (2 * np.pi / L) * np.fft.fftfreq(n)
t = np.linspace(0, 2 * np.pi, 21)


def nls_rhs(y, t):
    ut = y[:n] + 1j * y[n:]
    u = np.fft.ifft(ut)
    rhs = -0.5j * k**2 * ut + 1j * np.fft.fft(np.abs(u) ** 2 * u)
    return np.concatenate((rhs.real, rhs.imag))


sols = {}
for N in (1, 2):
    usol = solve_split(nls_rhs, N / np.cosh(x), t, n)
    sols[N] = usol
    arrays[f"ch11_nls_s{N}"] = np.linalg.svd(usol, compute_uv=False)
    arrays[f"ch11_nls_abs{N}"] = np.abs(usol)
    S = arrays[f"ch11_nls_s{N}"]
    print(f"NLS N={N}: sigma % =", 100 * S[:3] / S.sum())

# POD-Galerkin ROM for N = 2, r = 2: a' = A a + i T(a), u ~ Psi a.
U, S, _ = np.linalg.svd(sols[2], full_matrices=False)
r = 2
Psi = U[:, :r]
Psi_xx = np.fft.ifft(-(k**2)[:, None] * np.fft.fft(Psi, axis=0), axis=0)
A = Psi.conj().T @ (0.5j * Psi_xx)
T = np.einsum("xj,xk,xl,xm->jklm", Psi.conj(), Psi.conj(), Psi, Psi)


def rom_rhs(y, t):
    a = y[:r] + 1j * y[r:]
    rhs = A @ a + 1j * np.einsum("jklm,k,l,m->j", T, a.conj(), a, a)
    return np.concatenate((rhs.real, rhs.imag))


a0 = Psi.conj().T @ (2 / np.cosh(x))
tf = np.linspace(0, 2 * np.pi, 101)
y = integrate.odeint(rom_rhs, np.concatenate((a0.real, a0.imag)), tf, **TOL)
a = (y[:, :r] + 1j * y[:, r:]).T
arrays["ch11_rom2_abs"] = np.abs(Psi @ a)
print("ROM N=2 r=2: |u(0, 2pi)| =", np.abs(Psi @ a)[n // 2, -1])

# --- 11.5: translation and rotation (Codes 11.5-11.7) -------------------------------
n, L = 200, 20
x = np.linspace(-L, L, n)
m, T_end, c = 41, 10, 3
t = np.linspace(0, T_end, m)
X = np.array([np.exp(-((x + 15 - c * tj) ** 2)) for tj in t]).T
arrays["ch11_translation_s"] = np.linalg.svd(X, compute_uv=False)

n, L = 100, 20
x = np.linspace(-L, L, n)
Xg, Yg = np.meshgrid(x, x)
R = np.sqrt(Xg**2 + Yg**2)
Xd = np.zeros((n**2, 100))
for jj in range(100):
    u = np.tanh(R) * np.cos(np.angle(Xg + 1j * Yg) - R + (jj + 1) / 10)
    Xd[:, jj] = (u * np.exp(-0.01 * R**2)).reshape(-1)
arrays["ch11_spiral_s"] = np.linalg.svd(Xd, compute_uv=False)
arrays["ch11_spiral_abs_s"] = np.linalg.svd(np.abs(Xd), compute_uv=False)
arrays["ch11_spiral_quintic_s"] = np.linalg.svd(Xd**5, compute_uv=False)

for name, arr in arrays.items():
    np.save(OUT / f"{name}.npy", np.asarray(arr, dtype=np.float64))
print(f"Wrote {len(arrays)} arrays to {OUT}")
