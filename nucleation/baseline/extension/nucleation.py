#!/usr/bin/env python3
"""Timed N1 extension and N3 simulations of the marked jump process."""

import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import brentq

from kernel import _advance, _rate_pair, fit_exponential_modes, mass, validate_exact_vs_modes
from support import MODELS, N1_MONITOR, _add_jump, _bound, _exp_wait, _frozen_tail, utc

HERE = Path(__file__).resolve().parent
ALPHAS = (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)
N3_TIMES = (10_000, 100_000, 1_000_000)
H1_TIMES = (3_000_000, 10_000_000)
YC = 0.743443
WORKERS = 12
BASE_RATE_PLUS, BASE_RATE_MINUS, GAIN, J1, JU, J2, MC = MODELS["asym_g2"]
TUBE_LIMIT = 1.0
N3_MIN_RADIUS = 0.75
N3_NOISE_MULTIPLE = 7.5
BINS_PER_UNIT = 1024


def load_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def load_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def elapsed_record(started, cpu_start):
    return {
        "end_utc": utc(),
        "wall_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu_start,
    }


def decay_table(decay):
    grid = np.arange(2 * BINS_PER_UNIT) / BINS_PER_UNIT
    return np.exp(-grid[:, None] * decay)


@njit(inline="always", fastmath={"contract"})
def _decay_step(state, decay, table, delta):
    if delta >= 2.0:
        _advance(state, decay, delta)
        return
    index = int(delta * BINS_PER_UNIT)
    fraction = delta - index / BINS_PER_UNIT
    for mode in range(state.size):
        x = -decay[mode] * fraction
        # Taylor through order 7, with |x| <= 30/1024.
        polynomial = 1 + x * (1 + x * (0.5 + x * (1 / 6 + x * (
            1 / 24 + x * (1 / 120 + x * (1 / 720 + x / 5040))))))
        state[mode] *= table[index, mode] * polynomial


@njit(inline="always")
def memory(state, when, alpha):
    return state.sum() / mass(max(when, 1.0), alpha)


@njit(nogil=True, fastmath={"contract"})
def natural(state, start, end, decay, weights, table, alpha, lower, upper):
    """Thin the bounded feedback rates, stopping at any monitored exit."""
    bound = _bound(BASE_RATE_PLUS, BASE_RATE_MINUS, GAIN)
    monitor = math.isfinite(lower) or math.isfinite(upper)
    next_check = min(start + N1_MONITOR, end) if monitor else end
    when = start
    proposals = 0
    accepted = 0
    if monitor:
        phi = memory(state, when, alpha)
        if phi < lower or phi > upper:
            return proposals, accepted, False, when
    candidate = when + _exp_wait(bound)
    while when < end:
        if candidate >= next_check:
            _decay_step(state, decay, table, next_check - when)
            when = next_check
            if monitor:
                phi = memory(state, when, alpha)
                if phi < lower or phi > upper:
                    return proposals, accepted, False, when
            next_check = min(when + N1_MONITOR, end) if monitor else end
            continue
        _decay_step(state, decay, table, candidate - when)
        when = candidate
        denominator = mass(max(when, 1.0), alpha)
        value = state.sum() / denominator
        if monitor and (value < lower or value > upper):
            return proposals, accepted, False, when
        forward, backward = _rate_pair(value, BASE_RATE_PLUS, BASE_RATE_MINUS, GAIN)
        draw = np.random.random() * bound
        proposals += 1
        if draw < forward + backward:
            _add_jump(state, 1 if draw < forward else -1, weights)
            accepted += 1
            if monitor:
                value = state.sum() / denominator
                if value < lower or value > upper:
                    return proposals, accepted, False, when
        candidate = when + _exp_wait(bound)
    return proposals, accepted, True, end


@njit(nogil=True)
def parent_path(seed, t0, decay, weights, table, alpha, radius):
    np.random.seed(seed)
    start = t0 / 2.0
    forward, backward = _rate_pair(J1, BASE_RATE_PLUS, BASE_RATE_MINUS, GAIN)
    state, points = _frozen_tail(start, 0.0, decay, weights, forward, backward)
    initial = memory(state, start, alpha)
    proposals, accepted, kept, reached = natural(
        state, start, t0, decay, weights, table, alpha, J1 - radius, J1 + radius,
    )
    return state, points, proposals, accepted, kept, initial, reached


@njit(nogil=True)
def pulse_path(seed, initial_state, t0, length, decay, weights, table, alpha):
    np.random.seed(seed)
    state = initial_state.copy()
    forward, backward = _rate_pair(MC, BASE_RATE_PLUS, BASE_RATE_MINUS, GAIN)
    additions, points = _frozen_tail(length, 0.0, decay, weights, forward, backward)
    _advance(state, decay, length)
    state += additions
    release = t0 + length
    end10 = t0 + min(t0, 10 * length)
    end100 = t0 + min(t0, 100 * length)
    phi_release = memory(state, release, alpha)
    proposals10, accepted10, _, _ = natural(
        state, release, end10, decay, weights, table, alpha, -math.inf, math.inf,
    )
    phi10 = memory(state, end10, alpha)
    proposals100, accepted100, _, _ = natural(
        state, end10, end100, decay, weights, table, alpha, -math.inf, math.inf,
    )
    return (phi_release, phi10, memory(state, end100, alpha), points,
            proposals10 + proposals100, accepted10 + accepted100)


@njit(nogil=True)
def baseline_path(seed, initial_state, start, end, decay, weights, table, alpha):
    np.random.seed(seed)
    state = initial_state.copy()
    proposals, accepted, stayed_low, reached = natural(
        state, start, end, decay, weights, table, alpha, -math.inf, MC,
    )
    return proposals, accepted, not stayed_low, reached, memory(state, reached, alpha)


def kernel_weight(length, t0, alpha):
    return mass(float(length), alpha) / mass(float(t0 + length), alpha)


def predicted_length(t0, alpha):
    root = brentq(lambda x: kernel_weight(math.expm1(x), t0, alpha) - YC,
                  0.0, math.log1p(t0))
    return math.expm1(root)


def n3_radius(t0, alpha, cap=TUBE_LIMIT):
    variance_rate = sum(_rate_pair.py_func(J1, BASE_RATE_PLUS, BASE_RATE_MINUS, GAIN))
    start = t0 / 2
    sigma = math.sqrt(variance_rate * mass(start, 2 * alpha)) / mass(start, alpha)
    radius = min(cap, max(N3_MIN_RADIUS, N3_NOISE_MULTIPLE * sigma))
    return radius, sigma


def validate():
    started = time.perf_counter()
    cpu_start = time.process_time()
    start_utc = utc()
    previous = load_json(HERE.parent / "initial" / "validation.json")
    kernels = {}
    exact = []
    for index, alpha in enumerate(ALPHAS):
        tmax = 2 * max(H1_TIMES) if alpha == 1.0 else 2 * max(N3_TIMES)
        if alpha == 1.0:
            decay = np.array(previous["kernel_decay"])
            weights = np.array(previous["kernel_weights"])
        else:
            decay, weights, _ = fit_exponential_modes(tmax, alpha=alpha)
        ages = np.r_[0.0, np.geomspace(1e-9, tmax, 120_000)]
        values = np.exp(-ages[:, None] * decay) @ weights
        rel = abs(values * (1 + ages)**alpha - 1.0)
        table = decay_table(decay)
        max_step_error = 0.0
        for dt in np.r_[np.linspace(0, 2, 3135), [2.01, 10.0, 1000.0]]:
            state = np.ones_like(decay)
            _decay_step(state, decay, table, float(dt))
            max_step_error = max(max_step_error, float(np.max(abs(state - np.exp(-decay * dt)))))
        path_errors = []
        for seed in range(24120100 + index * 10, 24120108 + index * 10):
            accepted, proposed, error, _, _ = validate_exact_vs_modes(
                seed, 1000.0, decay, weights, BASE_RATE_PLUS, BASE_RATE_MINUS, GAIN, 0.0, alpha,
            )
            path_errors.append(error)
            exact.append(dict(alpha=alpha, seed=seed, time=1000, proposals=proposed,
                              accepted=accepted, max_phi_error=error))
        assert np.max(rel) < 1e-4 and max(path_errors) < 1e-3 and max_step_error < 2e-15
        kernels[str(alpha)] = {
            "age_limit": tmax, "check_grid_size": len(ages),
            "max_kernel_relative_error": float(np.max(rel)),
            "age_of_max_error": float(ages[rel.argmax()]),
            "max_decay_step_absolute_error": max_step_error,
            "exact_history_max_phi_error": max(path_errors),
            "exact_history_n": len(path_errors),
            "decay": decay.tolist(), "weights": weights.tolist(),
        }
    with (HERE / "kernel_exact.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=exact[0].keys())
        writer.writeheader()
        writer.writerows(exact)
    save_json(HERE / "kernel_validation.json", {
        "start_utc": start_utc, **elapsed_record(started, cpu_start),
        "n_modes": 32, "kernels": kernels,
    })


def cell_key(alpha, t0):
    return f"{alpha}/{t0}"


def task_rows(cell, index, seed, rep, decay, weights, table, baselines):
    t0 = cell["t0"]
    alpha = cell["alpha"]
    parent_seed = seed + index * 1_000_000 + 100 * rep
    start = time.thread_time()
    state, points, proposals, accepted, kept, initial, reached = parent_path(
        parent_seed, float(t0), decay, weights, table, alpha, cell["radius"],
    )
    parent = {
        "alpha": alpha, "t0": t0, "rep": rep, "parent_seed": parent_seed,
        "radius": cell["radius"], "phi_at_check_start": float(initial),
        "kept": bool(kept), "before_check_start_frozen_points": points,
        "proposals": proposals, "accepted": accepted, "last_monitor_time": reached,
        "phi_last": float(memory(state, reached, alpha)),
        "cpu_seconds": time.thread_time() - start,
    }
    arms = []
    if not kept:
        return {"parent": parent, "arms": arms}
    if baselines and alpha > 1.0:
        baseline_start = time.thread_time()
        horizon_end = t0 + min(t0, 100 * max(cell["lengths"]))
        n_prop, n_acc, crossed, reached, phi = baseline_path(
            parent_seed + 99, state, float(t0), float(horizon_end),
            decay, weights, table, alpha,
        )
        parent["baseline"] = dict(seed=parent_seed + 99, horizon_end=horizon_end, crossed=bool(crossed),
                                  reached=reached, phi=phi, proposals=n_prop, accepted=n_acc,
                                  cpu_seconds=time.thread_time() - baseline_start)
    for arm_index, length in enumerate(cell["lengths"], 1):
        started = time.thread_time()
        arm_seed = parent_seed + cell.get("arm_seed_offset", 0) + arm_index
        phi_release, phi10, phi100, points, proposals, accepted = pulse_path(
            arm_seed, state, float(t0), float(length), decay, weights, table, alpha,
        )
        midpoint = (J1 + J2) / 2
        arms.append({
            "ell": length, "arm_seed": arm_seed, "phi_release": phi_release,
            "phi10": phi10, "phi100": phi100, "mc10": int(phi10 > MC), "mc100": int(phi100 > MC),
            "near10": int(phi10 > midpoint), "near100": int(phi100 > midpoint),
            "frozen_points": points, "proposals": proposals, "accepted": accepted,
            "cpu_seconds": time.thread_time() - started,
        })
    return {"parent": parent, "arms": arms}


def prepare(stage):
    if stage == "h1":
        lengths = ([32_000, 48_000, 56_000, 64_000, 88_000, 112_000],
                   [80_000, 110_000, 125_000, 140_000, 170_000, 220_000])
        cells = [dict(alpha=1.0, t0=t0, radius=1.0, repeats=12, lengths=grid)
                 for t0, grid in zip(H1_TIMES, lengths)]
        seed = 411000000
    else:
        positive_only = stage == "n3_positive"
        selected_alphas = [alpha for alpha in ALPHAS if alpha > 1] if positive_only else ALPHAS
        cap = 0.85 * (JU - J1) if positive_only else TUBE_LIMIT
        cells = []
        for alpha in selected_alphas:
            for t0 in N3_TIMES:
                star = predicted_length(t0, alpha)
                radius, sigma = n3_radius(t0, alpha, cap)
                lengths = sorted({max(1, round(star * factor)) for factor in (0.40, 0.58, 0.78, 1.0, 1.35, 1.8)})
                cells.append(dict(alpha=alpha, t0=t0, radius=radius, sigma=sigma,
                                  ell_star=star, repeats=12, lengths=lengths))
        seed = 521000000 if positive_only else 441000000
    save_json(HERE / f"{stage}_coarse_config.json", {
        "stage": "pilot", "experiment": "h1" if stage == "h1" else "n3",
        "seed": seed, "cells": cells, "workers": WORKERS,
        "baseline": stage != "h1", "start_utc": utc(),
    })


def summarize_run(batches, config):
    result = {}
    for batch in batches:
        key = batch["cell"]
        rates = result.setdefault(key, dict(attempted=0, kept=0, arms=0, proposals=0,
                                           frozen_points=0, wall_seconds=0.0, work_seconds=0.0,
                                           work_cpu_seconds=0.0, parent_cost=0.0, arm_cost=0.0,
                                           baseline_cost=0.0, baseline_repeats=0, baseline_crossings=0))
        rates["wall_seconds"] += batch["wall_seconds"]
        rates["work_seconds"] += batch["work_seconds"]
        rates["work_cpu_seconds"] += batch["work_cpu_seconds"]
        for row in batch["paths"]:
            parent, arms = row["parent"], row["arms"]
            rates["attempted"] += 1
            rates["kept"] += int(parent["kept"])
            rates["arms"] += len(arms)
            rates["proposals"] += parent["proposals"] + sum(arm["proposals"] for arm in arms)
            rates["frozen_points"] += parent["before_check_start_frozen_points"]
            rates["frozen_points"] += sum(arm["frozen_points"] for arm in arms)
            rates["parent_cost"] += parent["cpu_seconds"]
            rates["arm_cost"] += sum(arm["cpu_seconds"] for arm in arms)
            if "baseline" in parent:
                baseline = parent["baseline"]
                rates["baseline_repeats"] += 1
                rates["baseline_crossings"] += int(baseline["crossed"])
                rates["baseline_cost"] += baseline["cpu_seconds"]
                rates["proposals"] += baseline["proposals"]
    return {
        "config": config, "cells": result, "batches": len(batches),
        "wall_seconds": sum(b["wall_seconds"] for b in batches),
        "work_seconds": sum(b["work_seconds"] for b in batches),
        "work_cpu_seconds": sum(b["work_cpu_seconds"] for b in batches),
        "compiled_seconds": sum(b["compile_seconds"] for b in batches),
        "start_utc": batches[0]["start_utc"], "end_utc": batches[-1]["end_utc"],
    }


def ensure_budget(config, validated):
    for cell in config["cells"]:
        alpha = cell["alpha"]
        assert 2 * cell["t0"] <= validated[str(alpha)]["age_limit"]
        assert cell["lengths"] and max(cell["lengths"]) <= cell["t0"]
    if config["stage"] == "formal":
        cap = 4100 if config["experiment"] == "h1" else 600
        total_estimate = config.get("prior_estimate_seconds", 0) + config["estimate_seconds"]
        if not 0 < total_estimate <= cap:
            raise ValueError("Formal estimate exceeds the authorised budget.")
        names = config["pilot_runs"] if "pilot_runs" in config else [config["pilot_run"]]
        trials = [load_json(HERE / name.replace("h1_fine", "fine_pilot").replace("h1_coarse", "coarse_pilot")) for name in names]
        available = {key for trial in trials for key in trial["cells"]}
        if (sum(trial["wall_seconds"] for trial in trials) > 300
                or any(trial["config"]["workers"] != config["workers"] for trial in trials)
                or max(cell["t0"] for trial in trials for cell in trial["config"]["cells"])
                < max(cell["t0"] for cell in config["cells"])):
            raise ValueError("Formal grid lacks a matching pilot.")
        if not all(cell_key(cell["alpha"], cell["t0"]) in available for cell in config["cells"]):
            raise ValueError("Formal grid contains a cell with no matching pilot.")


def simulate(config_path, prefix, limit_batches=None):
    started = time.perf_counter()
    cpu_start = time.process_time()
    start_utc = utc()
    config = load_json(config_path)
    validated = load_json(HERE / "kernel_validation.json")["kernels"]
    ensure_budget(config, validated)
    output = HERE / f"{prefix}_paths.jsonl"
    summary_path = HERE / f"{prefix}_run.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)
    batches = load_rows(output) if output.exists() else []
    done = {(batch["cell"], row["parent"]["rep"])
            for batch in batches for row in batch["paths"]}
    kernels = {}
    for alpha in {c["alpha"] for c in config["cells"]}:
        data = validated[str(alpha)]
        decay = np.array(data["decay"])
        kernels[alpha] = (decay, np.array(data["weights"]), decay_table(decay))
    sample_alpha = config["cells"][0]["alpha"]
    decay, weights, table = kernels[sample_alpha]
    state, *_ = parent_path(1919, 2.0, decay, weights, table, sample_alpha, 1.0)
    pulse_path(1920, state, 2.0, 1.0, decay, weights, table, sample_alpha)
    if config.get("baseline"):
        baseline_path(1921, state, 2.0, 3.0, decay, weights, table, sample_alpha)
    compile_seconds = time.perf_counter() - started
    workers = config["workers"]
    completed_now = 0
    with output.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        for index, cell in enumerate(config["cells"]):
            key = cell_key(cell["alpha"], cell["t0"])
            decay, weights, table = kernels[cell["alpha"]]
            remaining = [rep for rep in range(cell["repeats"]) if (key, rep) not in done]
            for offset in range(0, len(remaining), workers):
                if limit_batches is not None and completed_now >= limit_batches:
                    return
                batch_started = time.perf_counter()
                batch_utc = utc()
                batch_cpu_start = time.process_time()
                reps = remaining[offset:offset + workers]
                args = (cell, cell.get("seed_index", index), config["seed"])
                tasks = [pool.submit(task_rows, *args, rep, decay, weights, table,
                                     config.get("baseline", False)) for rep in reps]
                paths = [task.result() for task in tasks]
                batch = {
                    "start_utc": start_utc if completed_now == 0 else batch_utc,
                    **elapsed_record(batch_started, batch_cpu_start),
                    "cell": key, "paths": paths, "workers": workers,
                }
                batch["work_seconds"] = batch["wall_seconds"]
                batch["work_cpu_seconds"] = batch["cpu_seconds"]
                batch["compile_seconds"] = compile_seconds if completed_now == 0 else 0.0
                batch["wall_seconds"] += batch["compile_seconds"]
                handle.write(json.dumps(batch, allow_nan=False, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                batches.append(batch)
                completed_now += 1
                print(f"{batch['end_utc']} {key} reps {reps[0]}–{reps[-1]}"
                      f" {batch['wall_seconds']:.2f}s", flush=True)
    summary = summarize_run(batches, config)
    summary["last_invocation"] = dict(start_utc=start_utc, **elapsed_record(started, cpu_start))
    save_json(summary_path, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "prepare", "simulate"))
    parser.add_argument("value", nargs="?")
    parser.add_argument("--prefix")
    parser.add_argument("--batches", type=int)
    args = parser.parse_args()
    if args.action == "validate":
        validate()
    elif args.action == "prepare":
        prepare(args.value)
    else:
        simulate(args.value, args.prefix, args.batches)


if __name__ == "__main__":
    main()
