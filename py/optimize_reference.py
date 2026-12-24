"""Reference answers for `skeg::optimize`, from solvers that work in other ways.

Writes crates/skeg/tests/reference/optimize.txt, which is part of the repository, so that the Rust
tests need no Python. `--check` compares the file with fresh answers instead of writing it.

* Slopes: CasADi's algorithmic differentiation, against the numbers with slopes in skeg.
* Plans: IPOPT, an interior-point method, on the same swing-up task. It gets the states as variables
  too (multiple shooting), and exact second derivatives. skeg has neither.
* Estimates: IPOPT again, on the readings of the same pendulum.
* Convex problems: Clarabel and OSQP through CVXPY. Both have to agree before they are written.

The model, the costs and the numbers have to match crates/skeg/examples/cart_pole/model.rs.

    pip install casadi cvxpy numpy
    python py/optimize_reference.py
"""
import sys
from pathlib import Path

import casadi as ca
import cvxpy as cp
import numpy as np

FILE = Path(__file__).resolve().parent.parent / "crates/skeg/tests/reference/optimize.txt"
answers = {}

# --- The pendulum on a cart -------------------------------------------------------------
CART, PENDULUM, LENGTH, FRICTION, GRAVITY = 0.5, 0.1, 0.3, 0.1, 9.81
STEP, STEPS = 0.05, 20


def rates(x, force):
    sin, cos = ca.sin(x[2]), ca.cos(x[2])
    # From the two equations of motion, solved for the accelerations:
    #   (M + m) p'' + m l a'' cos a - m l a'^2 sin a = F - d p'
    #   p'' cos a + l a'' - g sin a = 0
    left = ca.vertcat(
        ca.horzcat(CART + PENDULUM, PENDULUM * LENGTH * cos), ca.horzcat(cos, LENGTH)
    )
    right = ca.vertcat(
        force - FRICTION * x[1] + PENDULUM * LENGTH * x[3] ** 2 * sin, GRAVITY * sin
    )
    speeding = ca.solve(left, right)
    return ca.vertcat(x[1], speeding[0], x[3], speeding[1])


def after(x, u):
    k1 = rates(x, u)
    k2 = rates(x + STEP / 2 * k1, u)
    k3 = rates(x + STEP / 2 * k2, u)
    k4 = rates(x + STEP * k3, u)
    return x + STEP / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def cost(x, u):
    return (
        2 * (1 - ca.cos(x[2])) + x[0] ** 2 + 0.02 * x[1] ** 2 + 0.005 * x[3] ** 2 + 0.01 * u**2
    )


def final_cost(x):
    return 40 * (1 - ca.cos(x[2])) + 10 * x[0] ** 2 + 2 * x[1] ** 2 + 0.5 * x[3] ** 2


x, u = ca.SX.sym("x", 4), ca.SX.sym("u")
advance = ca.Function("advance", [x, u], [after(x, u)])

# --- Slopes -----------------------------------------------------------------------------
start, inputs = ca.SX.sym("start", 4), ca.SX.sym("inputs", STEPS)
state, total = start, 0
for k in range(STEPS):
    total += cost(state, inputs[k])
    state = advance(state, inputs[k])
total += final_cost(state)
slopes = ca.Function("slopes", [start, inputs], [total, ca.gradient(total, inputs)])

random = np.random.default_rng(1)
for i, spread in enumerate([0.0, 0.5, 2.0]):
    from_ = random.normal(size=4) * [0.2, 0.5, 2.0, 2.0]
    at = random.normal(size=STEPS) * spread
    value, gradient = slopes(from_, at)
    answers[f"slopes{i}.start"] = from_
    answers[f"slopes{i}.inputs"] = at
    answers[f"slopes{i}.cost"] = value
    answers[f"slopes{i}.gradient"] = gradient

# --- Plans ------------------------------------------------------------------------------
# (start, largest force, end of the rail, first guess for all inputs)
PLANS = [
    ([0.0, 0.0, 0.3, 0.0], 5.0, 10.0, 0.0),
    ([0.3, 0.0, 0.0, 0.0], 5.0, 10.0, 0.0),
    ([0.0, 1.0, -0.2, 0.5], 3.0, 10.0, 0.0),
    # These run into the end of the rail unless they plan for it.
    ([0.0, 1.0, -0.2, 0.5], 3.0, 0.4, 0.0),
    ([0.0, 0.0, 0.4, 0.0], 5.0, 0.1, 0.0),
    # Not hanging straight down, because both ways up would be equally good.
    ([0.0, 0.0, 3.0, 0.0], 5.0, 0.3, 0.3),
]
GUESSES = [
    -0.3,
    *(tuple(random.normal(size=STEPS) * 3) for _ in range(80)),
]
for i, (from_, force, rail, guess) in enumerate(PLANS):
    opti = ca.Opti()
    states, plan = opti.variable(4, STEPS + 1), opti.variable(1, STEPS)
    opti.subject_to(states[:, 0] == from_)
    total = final_cost(states[:, STEPS])
    for k in range(STEPS):
        total += cost(states[:, k], plan[k])
        opti.subject_to(states[:, k + 1] == advance(states[:, k], plan[k]))
        opti.subject_to(opti.bounded(-rail, states[0, k + 1], rail))
    opti.subject_to(opti.bounded(-force, plan, force))
    opti.minimize(total)
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "tol": 1e-10, "sb": "yes"})
    # There are several good ways, and it depends on the first guess which one a solver finds. So try
    # some, and keep them all. Begin where each guess leads.
    tries = []
    for first in {guess, *GUESSES}:
        state = np.array(from_, dtype=float)
        opti.set_initial(states[:, 0], state)
        for k in range(STEPS):
            force_k = first if np.isscalar(first) else first[k]
            opti.set_initial(plan[k], force_k)
            state = np.array(advance(state, force_k)).ravel()
            opti.set_initial(states[:, k + 1], state)
        try:
            tries.append(opti.solve())
        except RuntimeError:
            pass  # It did not find a way from there.
    ways = {}
    for solution in tries:
        ways.setdefault(round(solution.value(total), 4), solution)
    ways = [ways[cost_] for cost_ in sorted(ways)]
    reach = [np.abs(way.value(states)[0, 1:]).max() for way in ways]
    assert (max(reach) > rail - 1e-6) == (rail < 1), "the rail has to matter, or it proves nothing"
    answers[f"plan{i}.start"] = from_
    answers[f"plan{i}.limits"] = [force, rail, guess]
    answers[f"plan{i}.costs"] = [way.value(total) for way in ways]
    print(f"plan {i}:", ", ".join(f"{way.value(total):.6f} ({r:.2f} m)" for way, r in zip(ways, reach)))

# --- Convex problems: minimize x'Qx/2 + q'x in a set --------------------------------------
SIZE = 8
for name, limit in {
    "range": lambda x: [x >= -0.5, x <= 0.7],
    "ball": lambda x: [cp.norm(x - 0.1) <= 0.8],
    "shares": lambda x: [x >= 0, cp.sum(x) == 1.5],
}.items():
    root = random.normal(size=(SIZE, SIZE))
    # From easy to hard directions, with a ratio of about 1000.
    q_matrix = root @ np.diag(np.logspace(-1, 2, SIZE)) @ root.T / SIZE + 0.05 * np.eye(SIZE)
    q_vector = random.normal(size=SIZE) * 5
    point = cp.Variable(SIZE)
    problem = cp.Problem(
        cp.Minimize(cp.quad_form(point, cp.psd_wrap(q_matrix)) / 2 + q_vector @ point),
        limit(point),
    )
    problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    first = point.value.copy()
    if name != "ball":  # OSQP only knows straight limits.
        problem.solve(solver=cp.OSQP, eps_abs=1e-10, eps_rel=1e-10, max_iter=1_000_000)
        assert np.abs(point.value - first).max() < 1e-6, "the reference solvers disagree"
    answers[f"{name}.matrix"] = q_matrix
    answers[f"{name}.vector"] = q_vector
    answers[f"{name}.best"] = first

# --- Estimates: the most likely explanation of some readings ---------------------------------
# Position in m and angle in rad, with their noise. A random force in N and a random change of the
# turning rate in rad/s act in each step.
READINGS, SENSORS, PUSHES = 8, np.array([0.005, 0.01]), np.array([0.5, 0.1])
GUESS, SPREAD = np.array([0.1, 0.0, 0.2, 0.0]), np.array([0.2, 1.0, 0.3, 2.0])
# (start, whether one reading is wrong, end of the rail)
for i, (from_, is_wrong, rail) in enumerate(
    [
        ([0.0, 0.5, 0.1, 0.5], False, 10.0),
        ([0.0, 0.5, 0.1, 0.5], True, 10.0),
        ([0.1, 1.0, 0.1, 1.0], False, 0.2),
    ]
):
    forces = random.normal(size=READINGS) * 2
    seen, truth = [], np.array(from_)
    for k in range(READINGS):
        if k:
            truth = np.array(advance(truth, forces[k] + PUSHES[0] * random.normal())).ravel()
            truth[3] += PUSHES[1] * random.normal()
        if rail < 1:  # It bumps into the end and stays there.
            truth[0] = min(truth[0], rail)
        seen.append(truth[[0, 2]] + SENSORS * random.normal(size=2))
    seen = np.array(seen)
    if is_wrong:
        seen[5, 1] += 1.5
    opti = ca.Opti()
    states, pushes = opti.variable(4, READINGS), opti.variable(2, READINGS)
    total = ca.sumsqr((states[:, 0] - GUESS) / SPREAD) / 2
    opti.subject_to(pushes[:, 0] == 0)
    for k in range(READINGS):
        if k:
            after_ = advance(states[:, k - 1], forces[k] + PUSHES[0] * pushes[0, k])
            opti.subject_to(states[:, k] == after_ + ca.vertcat(0, 0, 0, PUSHES[1] * pushes[1, k]))
        total += ca.sumsqr(pushes[:, k]) / 2
        off = (states[[0, 2], k] - seen[k]) / SENSORS
        # Readings that are off by much more than 2.5 standard deviations pull no harder.
        for j in range(2):
            total += 2.5**2 * (ca.sqrt(1 + (off[j] / 2.5) ** 2) - 1) if is_wrong else off[j] ** 2 / 2
        opti.subject_to(opti.bounded(-rail, states[0, k], rail))
        opti.set_initial(states[:, k], [seen[k, 0], 0, seen[k, 1], 0])
    opti.minimize(total)
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "tol": 1e-11, "sb": "yes"})
    solution = opti.solve()
    best = solution.value(states)
    assert (best[0].max() > rail - 1e-6) == (rail < 1), "the rail has to matter, or it proves nothing"
    answers[f"seen{i}.settings"] = [float(is_wrong), rail]
    answers[f"seen{i}.forces"] = forces
    answers[f"seen{i}.readings"] = seen
    answers[f"seen{i}.states"] = best.T
    print(f"seen {i}: cost {solution.value(total):.6f}, reaches {best[0].max():.4f} m, off by {best[:, -1] - truth}")

# --- Write or compare ---------------------------------------------------------------------
fresh = {name: np.asarray(value, dtype=float).ravel() for name, value in answers.items()}
if "--check" in sys.argv:
    old = {}
    for line in FILE.read_text().splitlines():
        if not line.startswith("#"):
            name, values = line.split(" = ")
            old[name] = np.array(values.split(), dtype=float)
    assert old.keys() == fresh.keys(), "the file has other entries. Write it again"
    for name, values in fresh.items():
        off = np.abs(old[name] - values).max()
        assert off < 1e-5, f"{name} differs by {off}. Write the file again"
    print(f"{len(fresh)} entries match")
else:
    FILE.parent.mkdir(exist_ok=True)
    with FILE.open("w", newline="\n") as file:
        print("# Written by py/optimize_reference.py. Do not edit.", file=file)
        for name, values in fresh.items():
            print(name, "=", *(f"{value:.17g}" for value in values), file=file)
    print(f"{len(fresh)} entries written")
