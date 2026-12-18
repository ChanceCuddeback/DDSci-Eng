"""Export reference arrays for the Ch. 8 control tests (python-control + SciPy).

Mirrors CH08/CH08_SEC07_*.ipynb: the cart-pendulum model of Eq. 8.68 as printed
in the book. Writes output/reference/ch08_*.npy.
"""
from pathlib import Path

import control as ct
import numpy as np
from scipy.signal import cont2discrete

OUT = Path(__file__).resolve().parent.parent / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)

m, M, L, g, d = 1, 5, 2, -10, 1


def book_model(b):
    A = np.array([[0, 1, 0, 0],
                  [0, -d / M, b * m * g / M, 0],
                  [0, 0, 0, 1],
                  [0, -b * d / (M * L), -b * (m + M) * g / (M * L), 0]])
    B = np.array([[0], [1 / M], [0], [b / (M * L)]])
    return A, B


A_up, B_up = book_model(1)
A_dn, B_dn = book_model(-1)
C = np.array([[1.0, 0, 0, 0]])

K, S, _ = ct.lqr(A_up, B_up, np.eye(4), 1e-4)
Kf, P, _ = ct.lqe(A_dn, np.eye(4), C, np.eye(4), 1.0)
K_place = ct.place(A_up, B_up, [-1.0, -2.0, -3.0, -4.0])

# Observability Gramian of the reduced pendulum-down system (v, θ, ω), measuring v.
Ah, Bh = A_dn[1:, 1:], B_dn[1:]
sys_h = ct.ss(Ah, Bh, np.array([[1.0, 0, 0]]), 0)
Wo = ct.gram(sys_h, "o")

Ad, Bd, *_ = cont2discrete((A_dn, B_dn, C, np.zeros((1, 1))), 0.01, method="zoh")

arrays = {
    "ch08_lqr_K": K, "ch08_lqr_S": S, "ch08_lqe_Kf": Kf, "ch08_lqe_P": P,
    "ch08_place_K": K_place, "ch08_gram_obsv_v": Wo, "ch08_c2d_Ad": Ad, "ch08_c2d_Bd": Bd,
}
for name, arr in arrays.items():
    # Save column-major so Rust can read the flat buffer as faer's layout.
    np.save(OUT / f"{name}.npy", np.asfortranarray(np.atleast_2d(arr).astype(np.float64)))
print("K =", np.round(K, 4), "\nKf =", np.round(Kf.ravel(), 4))
