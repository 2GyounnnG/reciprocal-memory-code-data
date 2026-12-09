#!/usr/bin/env python3
"""Round 2 exponential-kernel and thinning helpers, with a delayed-kernel check."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import nnls


ROOT = Path(__file__).resolve().parents[1]
SEED_BASE = 20261208
KPLUS0 = 1.2
KMINUS0 = 1.0
PHI0 = 1.0
RADIUS = 0.02
GAMMA_ASYM = 2.0
J1_ASYM = -2.200990846067747
JU_ASYM = -0.17057330774603482
JC_ASYM = 0.9558985287437018
YC_ASYM = 0.7434426167709481


def fit_exponential_modes(t_max: float = 1.0e7, count: int = 32, alpha: float = 1.0):
    """Positive NNLS fit of (1+t)^-alpha on a logarithmic age grid."""
    age = np.geomspace(1.0e-6, t_max, 1800)
    decay = np.geomspace(1.0e-8, 30.0, count)
    design = np.exp(-age[:, None] * decay[None, :]) * (1.0 + age[:, None])**alpha
    weight, _ = nnls(design, np.ones(age.size), maxiter=100 * count)
    check_age = np.geomspace(1.0e-7, t_max, 50000)
    approximation = np.exp(-check_age[:, None] * decay[None, :]) @ weight
    relative_error = float(np.max(np.abs(approximation * (1.0 + check_age)**alpha - 1.0)))
    return decay, weight, relative_error


@njit
def _rate_pair(phi, a, b, gain):
    force = math.exp(0.5 * gain * math.tanh(phi))
    return a * force, b / force


@njit
def _memory(state, decay, weight, time):
    numerator = 0.0
    for i in range(state.size):
        numerator += weight[i] * state[i]
    denominator = math.log1p(max(time, 1.0))
    return numerator / denominator


@njit
def _advance(state, decay, delta):
    for i in range(state.size):
        state[i] *= math.exp(-decay[i] * delta)


@njit
def mass(age, alpha):
    log_age = math.log1p(age)
    power = 1.0 - alpha
    if power == 0.0:
        return log_age
    return math.expm1(power * log_age) / power


@njit
def validate_exact_vs_modes(seed, end_time, decay, weight, a, b, gain, delay, alpha=1.0):
    """Evaluate the exact and approximate kernels on one exact jump history."""
    np.random.seed(seed)
    bound = (a + b) * math.exp(0.5 * abs(gain))
    capacity = int(bound * end_time * 4.0 + 1000)
    event_time = np.empty(capacity, dtype=np.float64)
    event_mark = np.empty(capacity, dtype=np.float64)
    state = np.zeros(decay.size, dtype=np.float64)
    delayed_state = np.zeros_like(state)
    delayed_index = 0
    count = 0
    proposals = 0
    maximum_error = 0.0
    maximum_delayed_error = 0.0
    maximum_exact_abs = 0.0
    current = 0.0

    while True:
        u = max(np.random.random(), 1.0e-15)
        delta = -math.log(u) / bound
        next_time = current + delta
        if next_time >= end_time:
            break
        _advance(state, decay, delta)
        _advance(delayed_state, decay, delta)
        current = next_time

        exact_numerator = 0.0
        exact_delayed = 0.0
        for i in range(count):
            age = current - event_time[i]
            contribution = event_mark[i] / (1.0 + age)**alpha
            exact_numerator += contribution
            if age >= delay:
                exact_delayed += contribution
        while delayed_index < count and current - event_time[delayed_index] >= delay:
            age = current - event_time[delayed_index]
            for mode in range(state.size):
                delayed_state[mode] += event_mark[delayed_index] * math.exp(-decay[mode] * age)
            delayed_index += 1
        if delay > 0.0 and current >= 2 * delay:
            delayed_norm = mass(current, alpha) - mass(delay, alpha)
            mode_delayed = np.dot(weight, delayed_state)
            maximum_delayed_error = max(
                maximum_delayed_error, abs(exact_delayed - mode_delayed) / delayed_norm,
            )
        denominator = mass(max(current, 1.0), alpha)
        exact_phi = exact_numerator / denominator
        approximate_phi = np.dot(weight, state) / denominator
        error = abs(exact_phi - approximate_phi)
        maximum_error = max(maximum_error, error)
        maximum_exact_abs = max(maximum_exact_abs, abs(exact_phi))

        forward, backward = _rate_pair(exact_phi, a, b, gain)
        total = forward + backward
        proposals += 1
        if np.random.random() * bound < total:
            mark = 1.0 if np.random.random() * total < forward else -1.0
            event_time[count] = current
            event_mark[count] = mark
            count += 1
            for i in range(state.size):
                state[i] += mark
            exact_phi += mark / denominator
            approximate_phi = np.dot(weight, state) / denominator
            maximum_error = max(maximum_error, abs(exact_phi - approximate_phi))
            maximum_exact_abs = max(maximum_exact_abs, abs(exact_phi))

    return count, proposals, maximum_error, maximum_exact_abs, maximum_delayed_error


@njit
def _evolve(state, decay, weight, start, end, a, b, gain, control, frozen_memory,
            bound, monitor_center, monitor_radius, monitor_step):
    """Exact thinning with a fixed time mesh for path-tube and first-passage checks.

    control 0/2: freeze rates at frozen_memory; control 1: use the current Phi.
    A monitor interval is subdivided by every thinning proposal.
    """
    current = start
    proposals = 0
    left_tube = False
    escape_time = math.nan
    escape_phi = math.nan
    initial_phi = _memory(state, decay, weight, current)
    minimum_phi = initial_phi
    maximum_phi = initial_phi
    next_monitor = min(current + monitor_step, end)

    while current < end:
        wait = -math.log(max(np.random.random(), 1.0e-15)) / bound
        candidate = current + wait
        if candidate < next_monitor:
            _advance(state, decay, candidate - current)
            current = candidate
            phi = _memory(state, decay, weight, current)
            minimum_phi = min(minimum_phi, phi)
            maximum_phi = max(maximum_phi, phi)
            if monitor_radius > 0.0 and abs(phi - monitor_center) > monitor_radius:
                left_tube = True
            if math.isnan(escape_time) and monitor_radius > 0.0 and abs(phi - monitor_center) > monitor_radius:
                escape_time = current - start
                escape_phi = phi

            rate_phi = frozen_memory if control != 1 else phi
            forward, backward = _rate_pair(rate_phi, a, b, gain)
            total = forward + backward
            proposals += 1
            if np.random.random() * bound < total:
                mark = 1.0 if np.random.random() * total < forward else -1.0
                for i in range(state.size):
                    state[i] += mark
                phi = _memory(state, decay, weight, current)
                minimum_phi = min(minimum_phi, phi)
                maximum_phi = max(maximum_phi, phi)
                if monitor_radius > 0.0 and abs(phi - monitor_center) > monitor_radius:
                    left_tube = True
                    if math.isnan(escape_time):
                        escape_time = current - start
                        escape_phi = phi
        else:
            _advance(state, decay, next_monitor - current)
            current = next_monitor
            phi = _memory(state, decay, weight, current)
            minimum_phi = min(minimum_phi, phi)
            maximum_phi = max(maximum_phi, phi)
            if monitor_radius > 0.0 and abs(phi - monitor_center) > monitor_radius:
                left_tube = True
                if math.isnan(escape_time):
                    escape_time = current - start
                    escape_phi = phi
            next_monitor = min(current + monitor_step, end)

    return (current, proposals, left_tube, escape_time, escape_phi, initial_phi,
            minimum_phi, maximum_phi)


@njit
def n1_prehistory(seed, t0, decay, weight, a, b, gain, j1, s_time, radius, monitor_step):
    np.random.seed(seed)
    state = np.zeros(decay.size, dtype=np.float64)
    bound = (a + b) * math.exp(0.5 * abs(gain))
    _, proposals_1, _, _, _, _, _, _ = _evolve(
        state, decay, weight, 0.0, s_time, a, b, gain, 0, j1, bound,
        0.0, 0.0, monitor_step
    )
    _, proposals_2, left_tube, _, _, phi_at_start, minimum_phi, maximum_phi = _evolve(
        state, decay, weight, s_time, t0, a, b, gain, 1, j1, bound,
        j1, radius, monitor_step
    )
    return state, proposals_1 + proposals_2, left_tube, bound, phi_at_start, minimum_phi, maximum_phi


@njit
def n1_arm(seed, initial_state, t0, ell, decay, weight, a, b, gain, mc, bound, monitor_step):
    np.random.seed(seed)
    state = initial_state.copy()
    _, p1, _, _, _, _, _, _ = _evolve(
        state, decay, weight, t0, t0 + ell, a, b, gain, 0, mc, bound,
        0.0, 0.0, monitor_step
    )
    phi_at_release = _memory(state, decay, weight, t0 + ell)

    endpoint_10 = t0 + min(t0, 10.0 * ell)
    endpoint_100 = t0 + min(t0, 100.0 * ell)
    _, p2, _, _, _, _, _, _ = _evolve(
        state, decay, weight, t0 + ell, endpoint_10, a, b, gain, 1, mc, bound,
        0.0, 0.0, monitor_step
    )
    phi_10 = _memory(state, decay, weight, endpoint_10)
    _, p3, _, _, _, _, _, _ = _evolve(
        state, decay, weight, endpoint_10, endpoint_100, a, b, gain, 1, mc, bound,
        0.0, 0.0, monitor_step
    )
    phi_100 = _memory(state, decay, weight, endpoint_100)
    return phi_at_release, phi_10, phi_100, p1 + p2 + p3


@njit
def n2_prehistory(seed, hold_time, decay, weight, a, b, gain, ju, monitor_step):
    np.random.seed(seed)
    state = np.zeros(decay.size, dtype=np.float64)
    bound = (a + b) * math.exp(0.5 * abs(gain))
    _, proposals, _, _, _, _, _, _ = _evolve(
        state, decay, weight, 0.0, hold_time, a, b, gain, 0, ju, bound,
        0.0, 0.0, monitor_step
    )
    return state, proposals, bound


@njit
def n2_release(seed, initial_state, hold_time, horizon, decay, weight, a, b, gain,
               ju, radius, bound, monitor_step):
    np.random.seed(seed)
    state = initial_state.copy()
    start_phi = _memory(state, decay, weight, hold_time)
    if abs(start_phi - ju) > radius:
        return 0.0, start_phi, start_phi, 0, False
    _, proposals, _, escape, escape_phi, _, _, _ = _evolve(
        state, decay, weight, hold_time, hold_time + horizon, a, b, gain, 1, ju, bound,
        ju, radius, monitor_step
    )
    if math.isnan(escape):
        escape = horizon
        censored = True
    else:
        censored = False
    final_phi = _memory(state, decay, weight, hold_time + horizon)
    return escape, escape_phi, final_phi, proposals, censored


def wilson(successes: int, total: int, z: float = 1.959963984540054):
    if total == 0:
        return (math.nan, math.nan)
    p = successes / total
    den = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / den
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total**2)) / den
    return centre - half, centre + half


def write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_validation(args, decay, weight, kernel_error):
    rows = []
    start_cpu = time.process_time()
    start_wall = time.perf_counter()
    total_proposals = 0
    for replicate in range(args.replicates):
        events, proposals, max_error, max_abs, _ = validate_exact_vs_modes(
            SEED_BASE + replicate, args.end_time, decay, weight,
            KPLUS0, KMINUS0, GAMMA_ASYM, 8.0
        )
        rows.append({
            "seed": SEED_BASE + replicate,
            "T": args.end_time,
            "accepted_events": events,
            "proposals": proposals,
            "max_abs_phi_error": max_error,
            "max_abs_exact_phi": max_abs,
            "kernel_grid_max_relative_error": kernel_error,
        })
        total_proposals += proposals
    cpu = time.process_time() - start_cpu
    wall = time.perf_counter() - start_wall
    out = ROOT / "sims" / "validation_exact_vs_modes.csv"
    write_csv(out, list(rows[0]), rows)
    print(json.dumps({
        "kind": "deterministic method validation",
        "seed_base": SEED_BASE,
        "replicates": args.replicates,
        "T": args.end_time,
        "modes": int(decay.size),
        "kernel_grid_max_relative_error": kernel_error,
        "max_path_phi_absolute_error": max(r["max_abs_phi_error"] for r in rows),
        "threshold_1_over_log_T": 1.0 / math.log(args.end_time),
        "total_proposals": total_proposals,
        "proposal_rate_per_wall_second": total_proposals / wall,
        "proposal_rate_per_cpu_second": total_proposals / cpu,
        "cpu_seconds": cpu,
        "wall_seconds": wall,
        "output": str(out),
    }, indent=2))


def run_n1(args, decay, weight, kernel_error):
    grid = np.geomspace(args.x_min, args.x_max, args.x_count)
    rows = []
    start_cpu = time.process_time()
    start_wall = time.perf_counter()
    total_proposals = 0
    for t0_index, t0 in enumerate(args.t0):
        for replicate in range(args.replicates):
            seed = SEED_BASE + 100000 * t0_index + replicate
            state, pre_proposals, dropped, bound, phi_at_start, min_phi, max_phi = n1_prehistory(
                seed, float(t0), decay, weight, KPLUS0, KMINUS0, GAMMA_ASYM,
                J1_ASYM, args.s_time, args.tube_radius, args.monitor_step
            )
            total_proposals += pre_proposals
            for x_index, x in enumerate(grid):
                ell = float(x * t0**YC_ASYM)
                arm_seed = SEED_BASE + 10_000_000 + 1_000_000 * t0_index \
                           + 1_000 * replicate + x_index
                if dropped:
                    rows.append({
                        "seed": arm_seed,
                        "parent_seed": seed,
                        "T0": t0,
                        "yc": YC_ASYM,
                        "x": x,
                        "ell": ell,
                        "prehistory_dropped": 1,
                        "tube_radius": args.tube_radius,
                        "prehistory_monitor_step": args.monitor_step,
                        "phi_at_release_start": phi_at_start,
                        "prehistory_min_phi": min_phi,
                        "prehistory_max_phi": max_phi,
                        "phi_at_release": math.nan,
                        "phi_10ell_capped": math.nan,
                        "phi_100ell_capped": math.nan,
                        "success_release": "",
                        "success_10ell": "",
                        "success_100ell": "",
                        "proposals": 0,
                        "kernel_grid_max_relative_error": kernel_error,
                    })
                    continue
                release, phi10, phi100, proposals = n1_arm(
                    arm_seed, state, float(t0), ell, decay, weight,
                    KPLUS0, KMINUS0, GAMMA_ASYM, JC_ASYM, bound,
                    args.monitor_step
                )
                total_proposals += proposals
                rows.append({
                    "seed": arm_seed,
                    "parent_seed": seed,
                    "T0": t0,
                    "yc": YC_ASYM,
                    "x": x,
                    "ell": ell,
                    "prehistory_dropped": int(dropped),
                    "tube_radius": args.tube_radius,
                    "prehistory_monitor_step": args.monitor_step,
                    "phi_at_release_start": phi_at_start,
                    "prehistory_min_phi": min_phi,
                    "prehistory_max_phi": max_phi,
                    "phi_at_release": release,
                    "phi_10ell_capped": phi10,
                    "phi_100ell_capped": phi100,
                    "success_release": int(release > JC_ASYM),
                    "success_10ell": int(phi10 > JC_ASYM),
                    "success_100ell": int(phi100 > JC_ASYM),
                    "proposals": proposals,
                    "kernel_grid_max_relative_error": kernel_error,
                })
    cpu = time.process_time() - start_cpu
    wall = time.perf_counter() - start_wall
    out = ROOT / "sims" / args.output
    write_csv(out, list(rows[0]), rows)
    print(json.dumps({
        "kind": "N1 small-grid KMC",
        "seed_base": SEED_BASE,
        "replicates_per_T0": args.replicates,
        "T0": args.t0,
        "x_grid": grid.tolist(),
        "tube_radius": args.tube_radius,
        "monitor_step": args.monitor_step,
        "kernel_grid_max_relative_error": kernel_error,
        "total_proposals": total_proposals,
        "proposal_rate_per_wall_second": total_proposals / wall,
        "proposal_rate_per_cpu_second": total_proposals / cpu,
        "cpu_seconds": cpu,
        "wall_seconds": wall,
        "output": str(out),
    }, indent=2))


def _models():
    return [
        ("asym_g2", 1.2, 1.0, 2.0, JU_ASYM),
        ("sym_g1p5", 1.0, 1.0, 1.5, 0.0),
        ("sym_g2", 1.0, 1.0, 2.0, 0.0),
        ("sym_g3", 1.0, 1.0, 3.0, 0.0),
    ]


def run_n2(args, decay, weight, kernel_error):
    rows = []
    start_cpu = time.process_time()
    start_wall = time.perf_counter()
    total_proposals = 0
    for model_index, model in enumerate(_models()):
        name, a, b, gain, ju = model
        for hold_index, hold_time in enumerate(args.hold_time):
            for replicate in range(args.replicates):
                seed = SEED_BASE + 1_000_000 * model_index + 10_000 * hold_index + replicate
                state, pre_proposals, bound = n2_prehistory(
                    seed, float(hold_time), decay, weight, a, b, gain, ju,
                    args.monitor_step
                )
                total_proposals += pre_proposals
                for radius in args.radius:
                    release_seed = seed + int(radius * 1000)
                    horizon = args.horizon_factor * hold_time**args.horizon_exponent
                    escape, exit_phi, final_phi, proposals, censored = n2_release(
                        release_seed, state, float(hold_time), horizon, decay, weight,
                        a, b, gain, ju, radius, bound, args.monitor_step
                    )
                    total_proposals += proposals
                    rows.append({
                        "seed": release_seed,
                        "model": name,
                        "a": a,
                        "b": b,
                        "g": gain,
                        "ju": ju,
                        "slope_at_ju": (
                            a * math.exp(gain * math.tanh(ju) / 2.0)
                            + b * math.exp(-gain * math.tanh(ju) / 2.0)
                        ) * gain / 2.0 * (1.0 - math.tanh(ju) ** 2),
                        "hold_time": hold_time,
                        "radius": radius,
                        "horizon": horizon,
                        "phi_at_release": float(np.dot(weight, state) / math.log1p(max(hold_time, 1.0))),
                        "escape_time": escape,
                        "exit_phi": exit_phi,
                        "escape_side": -1 if exit_phi < ju else (1 if exit_phi > ju else 0),
                        "censored": int(censored),
                        "phi_at_horizon": final_phi,
                        "proposals": proposals,
                        "kernel_grid_max_relative_error": kernel_error,
                    })
    cpu = time.process_time() - start_cpu
    wall = time.perf_counter() - start_wall
    out = ROOT / "sims" / args.output
    write_csv(out, list(rows[0]), rows)
    print(json.dumps({
        "kind": "N2 small-grid KMC",
        "seed_base": SEED_BASE,
        "replicates_per_model_hold_radius": args.replicates,
        "hold_time": args.hold_time,
        "radii": args.radius,
        "horizon_factor": args.horizon_factor,
        "horizon_exponent": args.horizon_exponent,
        "monitor_step": args.monitor_step,
        "kernel_grid_max_relative_error": kernel_error,
        "total_proposals": total_proposals,
        "proposal_rate_per_wall_second": total_proposals / wall,
        "proposal_rate_per_cpu_second": total_proposals / cpu,
        "cpu_seconds": cpu,
        "wall_seconds": wall,
        "output": str(out),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--end-time", type=float, default=1000.0)
    validate.add_argument("--replicates", type=int, default=8)

    n1 = subparsers.add_parser("n1")
    n1.add_argument("--t0", type=float, nargs="+", default=[1000.0, 10000.0])
    n1.add_argument("--replicates", type=int, default=16)
    n1.add_argument("--x-min", type=float, default=0.1)
    n1.add_argument("--x-max", type=float, default=4.0)
    n1.add_argument("--x-count", type=int, default=7)
    n1.add_argument("--s-time", type=float, default=100.0)
    n1.add_argument("--tube-radius", type=float, default=RADIUS)
    n1.add_argument("--monitor-step", type=float, default=0.25)
    n1.add_argument("--output", type=str, default="n1_raw.csv")

    n2 = subparsers.add_parser("n2")
    n2.add_argument("--hold-time", type=float, nargs="+", default=[1000.0, 10000.0])
    n2.add_argument("--replicates", type=int, default=20)
    n2.add_argument("--radius", type=float, nargs="+", default=[0.3, 0.6])
    n2.add_argument("--horizon-factor", type=float, default=20.0)
    n2.add_argument("--horizon-exponent", type=float, default=0.5)
    n2.add_argument("--monitor-step", type=float, default=0.25)
    n2.add_argument("--output", type=str, default="n2_raw.csv")

    args = parser.parse_args()
    decay, weight, kernel_error = fit_exponential_modes()
    if args.command == "validate":
        run_validation(args, decay, weight, kernel_error)
    elif args.command == "n1":
        run_n1(args, decay, weight, kernel_error)
    else:
        run_n2(args, decay, weight, kernel_error)


if __name__ == "__main__":
    main()
