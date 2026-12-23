# Why there are two libraries

December 2026. How the control and estimation code is divided, and why.

## The goal

All control and estimation in one place, and all middleware in
[Surf](https://github.com/ChanceCuddeback/Surf). A controller that was designed on a computer has to run
on a small chip without being written again.

| Where | What | On |
|---|---|---|
| `skeg-lab` | finds and designs: data, decompositions, identification, plots | `faer`, any size, `f64`, heap |
| `skeg` | runs: controllers, estimators, filters | `nalgebra`, fixed sizes, `f32`, no heap |
| Surf | moves data: sensors, timestamps, waves, recording, shutdown | Embassy |

`skeg` knows nothing about the other two. Surf depends on it, and `skeg-lab` does as well, to hand
designs over.

## What we looked at

- **A new crate for chips (chosen).** The desktop code stays as it is and checks the new crate with
  different code and a different matrix library.
- **Making the existing crates `no_std`.** One code base, but `faer` needs a heap and sizes at run time.
- **`nalgebra` for everything.** One matrix library. In a test in December 2026, it was as fast as
  `faer` up to 100 × 100, but 3 to 5 times slower for large SVDs, and it has no eigenvectors for general
  matrices, which DMD needs. It would also have cost the independent check.

## Decisions

- **No clock.** `skeg` gets the elapsed time as a number. Surf turns timestamps into it.
- **Design in `f64`, run in `f32`.** Measured on the cart-pendulum: gains designed in `f32` were mostly
  within 3 %, and once almost 6 times too large. The same loop ran well in `f32` with a gain from `f64`.
- **Sampled designs only.** The continuous LQR of `skeg-lab` is unstable for the cart-pendulum at 10 Hz
  with a low cost for the force. `skeg::design` works on sampled systems, so that cannot happen.
- **The Riccati equation without large matrices.** Rust cannot express "twice the size of the state" as
  the size of a matrix yet. The doubling algorithm only needs matrices of the state's size.
- **A controller says nothing if the input is nonsense.** Repeating the last command would hide a dead
  sensor. With Surf, `trip_if_idle` then switches the actuator off.
- **The filter learns the command after the limit.** Otherwise, it would believe in a force that the motor
  never had.

- **Clock synchronization stays in Surf.** It estimates too, but what it estimates is the timestamps
  themselves. Nothing without a clock could use it. The same goes for smoothing by timestamp
  (`LowPass`, rolling windows), and for the checks that watch riders.
- **Time at rest counts in whole microseconds.** The motion sensor code has to know when something has been
  still for half a second. Sums of small steps in `f32` miss that by one reading now and then, and then a
  chip and a computer would disagree.

## Later

- A bias for each sensor as part of the filter.
- Model predictive control, for limits that a controller has to plan around.
- Measurements on a real chip.
