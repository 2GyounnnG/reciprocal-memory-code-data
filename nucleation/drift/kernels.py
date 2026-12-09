"""Fit and check the exponential modes and the log-kernel normalization."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, nnls


HERE = Path(__file__).resolve().parent
MAX_AGE = 2_000_000
LOG_MASS_BINS = 2048
LOG_MASS_STEP = math.log1p(MAX_AGE) / LOG_MASS_BINS


def log_e_plus_age(u):
    return u + math.log1p((math.e - 1) * math.exp(-u))


def exact_mass(t, q):
    u = math.log1p(t)
    if q == 1:
        return u
    return quad(lambda v: log_e_plus_age(v)**(q - 1), 0.0, u,
                epsabs=3e-13, epsrel=3e-13)[0]


def predicted_length(t0, q, y):
    root = brentq(lambda u: exact_mass(math.expm1(u), q)
                  / exact_mass(t0 + math.expm1(u), q) - y, 0, math.log1p(t0))
    return math.expm1(root)


@njit(inline="always")
def kernel_mass(age, coefficients):
    u = math.log1p(age)
    if coefficients.size == 0:
        return u
    i = min(coefficients.shape[0] - 1, int(u / LOG_MASS_STEP))
    delta = u - i * LOG_MASS_STEP
    return (((coefficients[i, 0] * delta + coefficients[i, 1]) * delta
             + coefficients[i, 2]) * delta + coefficients[i, 3])


@njit(inline="always")
def advance(state, decay, delta):
    for index in range(state.size):
        state[index] *= math.exp(-decay[index] * delta)


@njit(inline="always")
def log_kernel(age, q):
    return math.log(math.e + age)**(q - 1.0) / (1.0 + age)


@njit
def exact_history(seed, end, q, decay, weights, mass_coefficients):
    """Compare both numerator evaluations along one exact-feedback history."""
    np.random.seed(seed)
    bound = 1.2 * math.e + 1 / math.e
    events = np.empty(int(bound * end * 4 + 1000))
    marks = np.empty_like(events)
    state = np.zeros_like(weights)
    current = 0.0
    count = proposals = 0
    maximum_error = 0.0
    while current < end:
        delta = -math.log1p(-np.random.random()) / bound
        current += delta
        if current >= end:
            break
        advance(state, decay, delta)
        numerator = 0.0
        for i in range(count):
            numerator += marks[i] * log_kernel(current - events[i], q)
        denominator = kernel_mass(max(current, 1.0), mass_coefficients)
        exact_phi = numerator / denominator
        approximate_phi = state.sum() / denominator
        maximum_error = max(maximum_error, abs(exact_phi - approximate_phi))
        force = math.exp(math.tanh(exact_phi))
        forward, backward = 1.2 * force, 1 / force
        draw = np.random.random() * bound
        proposals += 1
        if draw < forward + backward:
            mark = 1 if draw < forward else -1
            events[count] = current
            marks[count] = mark
            count += 1
            state += mark * weights
            maximum_error = max(maximum_error, abs((numerator + mark - state.sum()) / denominator))
    return count, proposals, maximum_error


def load_kernel(q):
    if q == 1:
        old = HERE.parent / "baseline" / "initial" / "validation.json"
        old = json.loads(old.read_text())
        return np.array(old["kernel_decay"]), np.array(old["kernel_weights"]), np.empty((0, 4))
    data = json.loads((HERE / f"kernel_q{q:g}.json").read_text())
    decay, weights = np.array(data["decay"]), np.array(data["weights"])
    return decay, weights, np.load(HERE / f"mass_q{q:g}.npy", allow_pickle=False)


def validate(q):
    if q == 1:
        decay, weights, coefficients = load_kernel(q)
    else:
        # Round four's relative-error NNLS with a new target for each q.
        t_fit = np.r_[0.0, np.geomspace(1e-6, MAX_AGE, 1800)]
        decay = np.geomspace(1e-8, 30, 32)
        target = np.log(np.e + t_fit)**(q - 1) / (1 + t_fit)
        design = np.exp(-t_fit[:, None] * decay) / target[:, None]
        weights, _ = nnls(design, np.ones(len(t_fit)), maxiter=100 * len(decay))
        u = np.arange(LOG_MASS_BINS + 1) * LOG_MASS_STEP
        mass = np.array([exact_mass(math.expm1(v), q) for v in u])
        coefficients = np.ascontiguousarray(CubicSpline(u, mass).c.T)
    check = np.r_[0.0, np.geomspace(1e-9, MAX_AGE, 120_000)]
    target = np.log(np.e + check)**(q - 1) / (1 + check)
    approximation = np.exp(-check[:, None] * decay) @ weights
    rel = abs(approximation / target - 1)
    modes_mass = np.sum(weights * -np.expm1(-decay * MAX_AGE) / decay)
    mass_at_max = exact_mass(MAX_AGE, q)
    u = (np.arange(LOG_MASS_BINS) + 0.37) * LOG_MASS_STEP
    age = np.r_[np.expm1(u), float(MAX_AGE)]
    norm_rel = max(abs(kernel_mass(t, coefficients) / exact_mass(t, q) - 1) for t in age)
    start_seed = {1.0: 631600100, 2.0: 631600200, 0.5: 631600300}[q]
    hist = []
    for seed in range(start_seed, start_seed + 8):
        accepted, proposals, error = exact_history(seed, 1000.0, q, decay, weights, coefficients)
        hist.append(dict(seed=seed, accepted=accepted, proposals=proposals, max_phi_abs_error=error))
    max_phi_error = max(row["max_phi_abs_error"] for row in hist)
    assert max(rel) < 1e-4 and norm_rel < 1e-8 and max_phi_error < 1e-3
    if q != 1:
        with (HERE / f"mass_q{q:g}.npy").open("xb") as handle:
            np.save(handle, coefficients, allow_pickle=False)
    y = json.loads((HERE / "model_design.json").read_text())["E3"]["baseline"]["y"]
    t0_grid = (10_000, 100_000, 300_000, 1_000_000)
    data = dict(q=q, age_limit=MAX_AGE, grid_points=len(check), max_rel_error=float(max(rel)),
                age_of_max_error=float(check[rel.argmax()]), rel_error_at_max_age=float(rel[-1]),
                mass_at_max_age=mass_at_max, modes_mass_rel_error_at_max_age=modes_mass / mass_at_max - 1,
                max_D_interpolant_rel_error=float(norm_rel), max_history_phi_abs_error=max_phi_error,
                exact_history_time=1000, exact_histories=hist,
                predicted_ell_star={str(t0): predicted_length(t0, q, y) for t0 in t0_grid},
                conjectured_asymptotic_exponent=y**(1 / q),
                decay=decay.tolist(), weights=weights.tolist())
    with (HERE / f"kernel_q{q:g}.json").open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"q={q:g}: K max relative error {max(rel):.6g}, at T_max {rel[-1]:.6g}, "
          f"D max interpolation error {norm_rel:.6g}, exact histories max Phi error {max_phi_error:.6g}",
          flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        validate(float(arg))
