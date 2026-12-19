# dds: Data-Driven Science & Engineering in Rust

Working through Brunton & Kutz, *Data-Driven Science and Engineering*, as a
reusable Rust library plus one example package per chapter.

## Layout

```
crates/
  dds/            umbrella crate: re-exports everything behind Cargo features
  dds-core/       Mat type (faer), errors, grids (linspace/logspace), image + .mat I/O,
                  expm/solve/inv/rank
  dds-decomp/     Ch 1: SVD + truncation, optimal hard threshold, randomized SVD, PCA
  dds-spectral/   Ch 2: FFT/IFFT, PSD, fftfreq, spectral derivative
  dds-dynamics/   RK4 integration, numeric linearization; Lorenz, pendulum, cart-pendulum
  dds-control/    Ch 8: StateSpace, ctrb/obsv, CARE, LQR, LQE (Kalman), place,
                  Lyapunov/Gramians, c2d (ZOH), lsim/step/impulse; TransferFunction
                  (arithmetic, feedback, ss2tf/tf2ss), Bode, margins, H∞ norm;
                  Ch 9: discrete models + dlyap, Hankel singular values, balanced
                  truncation, balanced POD; Butterworth filters and sample-by-sample
                  IIR / discretized transfer functions (Ch 10)
  dds-sysid/      Ch 7, 9: Hankel matrices, snapshot shift pairs, ERA, OKID (DMD/SINDy to come)
  dds-mlc/        Ch 10: binary-coded genetic algorithm, extremum-seeking control
  dds-plot/       Figure grids of line plots (linear/log axes) and matrix images (plotters)
examples/
  common/         paths (data/, output/) and timing helpers for the examples
  ch01-svd/       svd_image_compression, rsvd_comparison, optimal_threshold
  ch08-control/   lqr_cart_pendulum, lqr_vs_pole_placement, kalman_cart_pendulum,
                  lqg_cart_pendulum, sensor_selection (8.7); cruise_control (8.1);
                  bode_spring_mass, sensitivity, plant_inversion, rhp_zero_root_locus,
                  lqg_robustness (8.8)
  ch08-cartpole-app/  interactive egui app: tune LQR/LQG, noise, sensors, plant mismatch live
  ch09-balanced/  gramian_ellipses, balanced_truncation, era_okid, okid_impulse
  ch10-data-driven-control/  ga_pid (10.2); esc_static, esc_rhp_zero (10.3)
reference/
  databook_python/  git submodule: the book's Python notebooks and DATA/
py/               Python scripts that export reference arrays (.npy) for comparison tests
pixi.toml         Python environment for the notebooks and reference scripts
data/             extra datasets of your own (not committed)
output/           generated figures and reference arrays (not committed)
```

Dependency direction: `dds-core` ← `dds-decomp`, `dds-control` ← `dds-sysid`;
`dds-core` ← `dds-control` ← `dds-mlc`;
everything else depends only on `dds-core`; `dds` depends on all of them.

## Setup

```sh
git clone --recurse-submodules <this repo>     # or: git submodule update --init
pixi install                                   # Python env for notebooks (optional)
```

## Running

```sh
cargo test --workspace
cargo run -p ch01-svd --bin svd_image_compression   # -> output/ch01/*.png
cargo run -p ch01-svd --bin rsvd_comparison
cargo run -p ch01-svd --bin optimal_threshold
cargo run -p ch08-control --bin lqr_cart_pendulum     # -> output/ch08/*.png
cargo run -p ch08-control --bin lqr_cart_pendulum -- --exact
cargo run -p ch08-control --bin lqg_cart_pendulum -- --no-disturbance
cargo run -p ch08-control --bin bode_spring_mass      # Figs 8.23–8.25, ss2tf/tf2ss
cargo run -p ch08-control --bin lqg_robustness        # Doyle 1978: LQR vs LQG margins
cargo run -p ch08-cartpole-app --release          # interactive cart-pendulum (egui)
cargo run -p ch09-balanced --bin balanced_truncation  # Figs 9.3–9.4 -> output/ch09/*.png
cargo run -p ch09-balanced --bin era_okid             # Figs 9.6–9.7
cargo run -p ch10-data-driven-control --bin ga_pid       # Figs 10.11–10.15 -> output/ch10/*.png
cargo run -p ch10-data-driven-control --bin esc_static   # Figs 10.18–10.19
cargo run -p ch10-data-driven-control --bin esc_rhp_zero # Fig 10.21
```

Examples read the book's data from the submodule (`dds_examples::data_path`).
Without it, the Chapter 1 image examples fall back to a synthetic image.

### Errata found along the way

- **Eq. 8.68 (cart-pendulum linearization)** has a sign error for the pendulum-up
  case: `∂v̇/∂θ` is `−mg/M` at both fixed points, not `b·mg/M`. This is verified by
  numerical linearization (`dds_dynamics::linearize`). `CartPendulum::book_linear_model`
  reproduces the book; `CartPendulum::linear_model` is the exact Jacobian. The Ch 8
  examples use the book's model by default (pass `--exact` to switch). The exception
  is `lqg_cart_pendulum`: LQG designed on the book's model is unstable on the real
  plant (closed-loop eigenvalue ≈ +4.0), so it uses the exact model unless `--book`.
- **OKID in the Python notebook (`CH09_SEC03_ERA_OKID`)** sums Eq. 9.55 only to
  `k − 1` (`for i in range(k-1)`), dropping one term per Markov parameter. On the
  book's test system it recovers the impulse response with about 48% error, and more
  data does not help; with the sum to `k` (as in the book's equation and MATLAB code)
  the error is 1%. `py/ch09_reference.py` prints both.
- **`control.balred` is continuous-time only** (python-control 0.10 hard-codes
  `dico = 'C'`). The Ch 9 notebook applies it to the discrete test system, which
  then keeps the 45 poles with Re z > 0 as "unstable" and returns an order-45 model
  instead of the order-10 balanced truncation of Fig. 9.4. `dds-control`'s `balred`
  is checked against SLICOT's AB09AD called with `dico = 'D'` instead.
- **Fig. 9.3** says the first 10 Hankel singular values hold 92.9% of the energy;
  for the system in `DATA/testSys_ABCD.mat` it is 92.2% (confirmed independently
  with SciPy), so the book's figure presumably came from a different `drss` draw.
- **ESC through a right-half-plane zero (Sec. 10.3, Fig. 10.21)**: with the
  compensator `50 (s − 4)/(s − 0.01)` as printed, the loop climbs instead of
  descending and overflows by `t ≈ 55`; it needs a minus sign to seek the minimum
  of `J`, which the Simulink diagram must carry in an unlabeled block. The formula
  also writes the change in the objective as `0.05 δ(t − 10)`, while the Simulink
  block is a step ("Step in J"); `esc_rhp_zero` uses the step.
- **Code 10.1** is cut off in the PDF after the `lsim` line; the cost is the LQR
  cost stated in the text, `J = ∫ Q (1 − y)² + R u² dt` (rectangle rule).

## Comparing against the Python reference

```sh
pixi run notebook                              # browse the reference notebooks in Jupyter
pixi run run-notebook reference/databook_python/CH01/CH01_SEC02.ipynb   # execute one -> output/notebooks/
pixi run test-ref                              # export .npy from py/*.py, then run ignored Rust tests
```

Tests that need the submodule or Python output are `#[ignore]`d, so plain
`cargo test` works with neither. Environments: `default` (numpy, scipy,
python-control, scikit-learn, ...), `extras` (librosa, tensorly) and `ml`
(TensorFlow/Keras from PyPI): `pixi run -e ml ...`.

The notebooks follow the 2019 first edition; section numbers may differ from
the second edition. They convert images with `np.mean(A, -1)`; use
`image_io::GrayMethod::Mean` to match.

## Using it from another project

```toml
[dependencies]
dds = { path = "../DDSci-Eng/crates/dds" }
# or pick modules:
dds = { path = "../DDSci-Eng/crates/dds", default-features = false, features = ["control", "dynamics"] }
# or depend on one crate directly:
dds-decomp = { path = "../DDSci-Eng/crates/dds-decomp" }
```

```rust
use dds::prelude::*;

let x = Mat::from_fn(100, 50, |i, j| ((i * j) as f64).sin());
let svd = Svd::new(x.as_ref())?;
let x10 = svd.reconstruct(10);
```

## Conventions

- `Mat` is `faer::Mat<f64>` (column-major). `dds::faer` re-exports the exact faer version.
- Snapshot/data matrices store **states as columns** (DMD, SINDy, POD), except `Pca`,
  which takes **observations as rows** like the book's PCA section.
- Images load as grayscale matrices in `[0, 1]`, with pixel `(row, col)` at entry `(row, col)`.
- Library crates return `dds_core::Result`; examples use `anyhow`.
- Dependencies are pinned to a minor version in the root `Cargo.toml`, because
  most of them are pre-1.0 and break on minor bumps.

## Adding a chapter

1. Put reusable algorithms in the matching `crates/dds-*` crate, with unit tests.
2. Create `examples/chNN-topic/` (copy `ch01-svd/Cargo.toml`), one binary per figure in `src/bin/`.
3. Write figures to `dds_examples::output_path("chNN", "name.png")`.
4. Optional: add `py/chNN_*_reference.py` exporting `.npy` arrays, add it to the
   `export-ref` task in `pixi.toml`, and compare in an `#[ignore]` test.

## Workflow

Branches (`main` / `dev` / `feature/*`), CI and the lint policy are described in
[CONTRIBUTING.md](CONTRIBUTING.md). Run `pixi run ci` before pushing.
