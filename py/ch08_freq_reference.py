"""Export reference arrays for the Ch. 8.8 frequency-domain tests (python-control + SciPy).

Mirrors CH08/CH08_SEC08_*.ipynb: transfer functions, Bode data, stability
margins and H-infinity norms. Writes output/reference/ch08_freq_*.npy.
"""
from pathlib import Path

import control as ct
import numpy as np
from scipy.signal import tf2ss

OUT = Path(__file__).resolve().parent.parent / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)

s = ct.tf("s")
arrays = {}

# Spring-mass-damper (Eq. 8.78) and the book's state-space realization.
A = np.array([[0.0, 1.0], [-2.0, -1.0]])
B = np.array([[0.0], [1.0]])
C = np.array([[1.0, 0.0]])
G_ss = ct.ss2tf(ct.ss(A, B, C, 0))
arrays["ch08_freq_ss2tf_num"] = np.trim_zeros(G_ss.num[0][0], "f")
arrays["ch08_freq_ss2tf_den"] = G_ss.den[0][0]

# tf2ss in SciPy matches MATLAB's controllable canonical form.
for name, (num, den) in {
    "spring": ([1.0], [1.0, 1.0, 2.0]),
    "feedthrough": ([2.0, 3.0, -1.0], [1.0, 4.0, 5.0]),
}.items():
    for part, mat in zip("ABCD", tf2ss(num, den)):
        arrays[f"ch08_freq_tf2ss_{name}_{part}"] = mat

# Bode data of G = 1/(s^2 + s + 2).
G = 1 / (s**2 + s + 2)
w = np.logspace(-1, 2, 50)
resp = ct.frequency_response(G, w)
arrays["ch08_freq_bode_w"] = w
arrays["ch08_freq_bode_mag"] = resp.magnitude.ravel()
arrays["ch08_freq_bode_phase_deg"] = np.degrees(resp.phase.ravel())

# Margins: [gm, pm (deg), sm, w_pc, w_gc, w_sm].
loops = {
    "cubic": 4 / (s + 1) ** 3,
    "third_order": 1 / (s * (s + 1) * (0.5 * s + 1)),
    "rhp_zero": (2 - s) / ((s + 1) * (s + 3)),
}
for name, L in loops.items():
    arrays[f"ch08_freq_margins_{name}"] = np.array(ct.stability_margins(L), dtype=float)

# H-infinity norms (SLICOT AB13DD via slycot).
arrays["ch08_freq_hinf_spring"] = np.array([ct.linfnorm(G)[0]])
arrays["ch08_freq_hinf_feedthrough"] = np.array([ct.linfnorm((s + 2) / (s + 1))[0]])

# MIMO: the book's pendulum-up model under LQR (Q = I, R = 1e-4), all states out.
m, M, Lp, g, d = 1, 5, 2, -10, 1
A_up = np.array([[0, 1, 0, 0],
                 [0, -d / M, m * g / M, 0],
                 [0, 0, 0, 1],
                 [0, -d / (M * Lp), -(m + M) * g / (M * Lp), 0]])
B_up = np.array([[0], [1 / M], [0], [1 / (M * Lp)]])
K, _, _ = ct.lqr(A_up, B_up, np.eye(4), 1e-4)
cl = ct.ss(A_up - B_up @ K, B_up, np.eye(4), np.zeros((4, 1)))
arrays["ch08_freq_hinf_lqr_closed_loop"] = np.array([ct.linfnorm(cl)[0]])

for name, arr in arrays.items():
    # Column-major so Rust can read the flat buffer as faer's layout.
    np.save(OUT / f"{name}.npy", np.asfortranarray(np.atleast_1d(arr).astype(np.float64)))
for name in loops:
    print(name, np.round(arrays[f"ch08_freq_margins_{name}"], 6))
print("hinf spring", arrays["ch08_freq_hinf_spring"], "lqr cl", arrays["ch08_freq_hinf_lqr_closed_loop"])
