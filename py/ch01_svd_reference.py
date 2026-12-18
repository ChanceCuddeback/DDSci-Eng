"""Export reference arrays for the Ch. 1 SVD image example (mirrors CH01/CH01_SEC02.ipynb).

Run: pixi run export-ref
Writes output/reference/ch01_dog_*.npy, which the ignored tests in
examples/ch01-svd/tests/ compare against.
"""
from pathlib import Path

import numpy as np
from matplotlib.image import imread

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)

A = imread(ROOT / "reference" / "databook_python" / "DATA" / "dog.jpg")
X = np.mean(A, -1) / 255.0  # notebook's conversion, scaled to [0, 1] like the Rust loader
U, S, VT = np.linalg.svd(X, full_matrices=False)

ranks = np.array([5, 20, 100], dtype=np.float64)
rel_err = np.array(
    [np.linalg.norm(X - U[:, :r] @ np.diag(S[:r]) @ VT[:r, :]) / np.linalg.norm(X) for r in (5, 20, 100)]
)
np.save(OUT / "ch01_dog_singular_values.npy", S)
np.save(OUT / "ch01_dog_ranks.npy", ranks)
np.save(OUT / "ch01_dog_rel_err.npy", rel_err)
print(f"X {X.shape}, sigma_1..3 = {S[:3]}, rel. errors at r=5,20,100: {rel_err}")
