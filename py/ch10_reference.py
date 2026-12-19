"""Export reference arrays for the Ch. 10 tests (SciPy + python-control).

* Extremum-seeking control: the loops of CH10/CH10_SEC03_ESCfixed.ipynb and
  CH10_SEC03_ESCsinusoidal.ipynb, copied verbatim (Figs. 10.18-10.19).
* Butterworth coefficients from scipy.signal.butter, to check our design.
* The PID cost of the book's genetic-algorithm example (Sec. 10.2, Code 10.1)
  for a few gain sets, with python-control step responses, and the optimum
  found by Nelder-Mead from several starts, to compare with the GA.

The book has no Python for Sec. 10.2; the cost follows Code 10.1:
K = KP + KI/s + KD s/(1 + 0.001 s), G = 1/(s(s^2 + s + 1)), unit step over
t = 0:0.001:20, J = dt * sum(Q (1 - y)^2 + R u^2) with Q = 1, R = 0.001, and u
the control signal K applied to the error 1 - y (here the step response of
K/(1 + KG), which is the same signal).

Writes output/reference/ch10_*.npy.
"""
from pathlib import Path

import control as ct
import numpy as np
from scipy import optimize, signal

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)
arrays = {}


def esc_notebook(J, freq, T):
    """The extremum-seeking loop of the CH10 notebooks, unchanged."""
    u = 0
    y0 = J(u, 0)
    dt = 1 / freq
    A = 0.2
    omega = 10 * 2 * np.pi
    phase = 0
    K = 5
    butterorder = 1
    butterfreq = 2
    butterfreq = butterfreq / (freq / 2)
    b, a = signal.butter(butterorder, butterfreq, 'highpass')
    ys = np.zeros(butterorder + 1) + y0
    HPF = np.zeros(butterorder + 1)

    uhat = u
    yvals = np.zeros(int(T / dt))
    uhats = np.zeros_like(yvals)
    uvals = np.zeros_like(yvals)
    for ii in range(int(T / dt)):
        t = ii * dt
        yvals[ii] = J(u, t)
        for k in range(butterorder):
            ys[k] = ys[k + 1]
            HPF[k] = HPF[k + 1]
        ys[butterorder] = yvals[ii]
        HPFnew = 0
        for k in range(butterorder + 1):
            HPFnew = HPFnew + b[k] * ys[butterorder - k]
        for k in range(1, butterorder + 1):
            HPFnew = HPFnew - a[k] * HPF[butterorder - k]
        HPF[butterorder] = HPFnew
        xi = HPFnew * np.sin(omega * t + phase)
        uhat = uhat + xi * K * dt
        u = uhat + A * np.sin(omega * t + phase)
        uhats[ii] = uhat
        uvals[ii] = u
    return yvals, uhats, uvals


# Fig. 10.18: static quadratic, sampled at 10*2*pi Hz for 10 s.
y, uh, uv = esc_notebook(lambda u, t: 25 - (5 - u) ** 2, 10 * 2 * np.pi, 10)
arrays.update(ch10_esc_fixed_j=y, ch10_esc_fixed_uhat=uh, ch10_esc_fixed_u=uv)
# Fig. 10.19: slowly moving optimum, sampled at 100 Hz for 100 s.
y, uh, uv = esc_notebook(lambda u, t: 25 - (5 - u - np.sin(t)) ** 2, 100, 100)
arrays.update(ch10_esc_sin_j=y, ch10_esc_sin_uhat=uh, ch10_esc_sin_u=uv)

for band in ("lowpass", "highpass"):
    for order in range(1, 6):
        for wn in (0.04, 0.3):
            b, a = signal.butter(order, wn, band)
            tag = f"ch10_butter_{band}_{order}_{int(wn * 100):02d}"
            arrays[f"{tag}_b"] = b
            arrays[f"{tag}_a"] = a

# Sec. 10.2: PID cost.
s = ct.tf("s")
G = 1 / (s * (s * s + s + 1))
dt = 0.001
t = np.arange(0, 20 + dt / 2, dt)


def pid_cost(gains):
    kp, ki, kd = gains
    K = kp + ki / s + kd * s / (1 + 0.001 * s)
    y = ct.step_response(ct.feedback(K * G, 1), t).outputs
    u = ct.step_response(ct.feedback(K, G), t).outputs
    return dt * np.sum((1 - y) ** 2 + 0.001 * u ** 2)


gains = np.array([[1.0, 0.1, 0.5], [2.0, 0.5, 1.0], [0.5, 0.0, 0.2], [5.0, 1.0, 3.0]])
arrays["ch10_pid_gains"] = gains
arrays["ch10_pid_costs"] = np.array([pid_cost(g) for g in gains])


def bounded_cost(g):
    return pid_cost(g) if np.all(np.asarray(g) >= 0) else np.inf


best = None
for start in ([1.0, 0.1, 0.5], [5.0, 0.5, 2.0], [10.0, 1.0, 5.0]):
    res = optimize.minimize(bounded_cost, start, method="Nelder-Mead",
                            options=dict(xatol=1e-4, fatol=1e-8, maxiter=1500))
    if best is None or res.fun < best.fun:
        best = res
arrays["ch10_pid_optimum"] = np.append(best.x, best.fun)
print(f"PID optimum (Nelder-Mead): KP, KI, KD = {best.x}, J = {best.fun:.6f}")

for name, arr in arrays.items():
    np.save(OUT / f"{name}.npy", np.asfortranarray(np.atleast_1d(arr).astype(np.float64)))
print(f"wrote {len(arrays)} arrays to {OUT}")
