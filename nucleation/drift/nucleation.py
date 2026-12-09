#!/usr/bin/env python3
"""Round-four parent and pulse KMC with round-six rates and kernels."""

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from kernels import advance, kernel_mass, load_kernel
from model_design import KP, KM
from watchdog import utc

HERE = Path(__file__).resolve().parent
WORKERS = 12
N1_MONITOR = 0.25
RADIUS = 1.0
BINS_PER_UNIT = 1024
FORMAL_CAP = {"E3": 900, "E2": 1500, "E5": 1500}
ROUND7_CAP = {"P0": 400, "P1": 1200, "P2": 300, "P3": 400}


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
        advance(state, decay, delta)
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
def memory(state, when, mass_coefficients):
    return state.sum() / kernel_mass(max(when, 1.0), mass_coefficients)


@njit(inline="always")
def _exp_wait(rate):
    return -math.log1p(-np.random.random()) / rate


@njit(nogil=True)
def _frozen_tail(duration, decay, weights, forward, backward):
    """Draw the accepted points of a constant-rate thinning law in reverse time."""
    state = np.zeros_like(weights)
    total = forward + backward
    sign_cut = forward / total
    points = 0
    age = _exp_wait(total)
    while age < duration:
        jump = 1 if np.random.random() < sign_cut else -1
        for mode in range(state.size):
            exponent = decay[mode] * age
            if exponent > 64.0:
                break
            state[mode] += jump * math.exp(-exponent)
        points += 1
        age += _exp_wait(total)
    return state * weights, points


@njit(inline="always")
def _feedback(phi, parameters):
    s, xc, inv_sigma_sq, multiplier, constant, _ = parameters
    force = math.exp(math.tanh(phi))
    forward, backward = KP * force, KM / force
    f = forward - backward
    if s != 0.0:
        offset = phi - xc
        f += s * (f - phi) * math.exp(-0.5 * offset * offset * inv_sigma_sq)
    total = constant if constant > 0.0 else multiplier * (forward + backward)
    return (total + f) / 2, total


@njit(nogil=True, fastmath={"contract"})
def natural(state, start, end, decay, weights, table, mass_coefficients,
            parameters, lower, upper):
    """Thin the bounded feedback rates, stopping at any monitored exit."""
    bound = parameters[-1]
    monitor = math.isfinite(lower) or math.isfinite(upper)
    next_check = min(start + N1_MONITOR, end) if monitor else end
    when = start
    proposals = 0
    accepted = 0
    if monitor:
        phi = memory(state, when, mass_coefficients)
        if phi < lower or phi > upper:
            return proposals, accepted, False, when
    candidate = when + _exp_wait(bound)
    while when < end:
        if candidate >= next_check:
            _decay_step(state, decay, table, next_check - when)
            when = next_check
            if monitor:
                phi = memory(state, when, mass_coefficients)
                if phi < lower or phi > upper:
                    return proposals, accepted, False, when
            next_check = min(when + N1_MONITOR, end) if monitor else end
            continue
        _decay_step(state, decay, table, candidate - when)
        when = candidate
        denominator = kernel_mass(max(when, 1.0), mass_coefficients)
        value = state.sum() / denominator
        if monitor and (value < lower or value > upper):
            return proposals, accepted, False, when
        forward, total = _feedback(value, parameters)
        draw = np.random.random() * bound
        proposals += 1
        if draw < total:
            jump = 1 if draw < forward else -1
            for mode in range(state.size):
                state[mode] += jump * weights[mode]
            accepted += 1
            if monitor:
                value = state.sum() / denominator
                if value < lower or value > upper:
                    return proposals, accepted, False, when
        candidate = when + _exp_wait(bound)
    return proposals, accepted, True, end


@njit(nogil=True, fastmath={"contract"})
def natural_timed(state, start, end, decay, weights, table, mass_coefficients,
                  parameters, lower, upper, step):
    """Advance through the parent window while sampling tube occupancy."""
    bound = parameters[-1]
    when = start
    next_grid = start
    proposals = 0
    accepted = 0
    strict = True
    out_count = 0
    samples = 0
    candidate = when + _exp_wait(bound)

    while next_grid <= end + 1e-12:
        while candidate < next_grid:
            _decay_step(state, decay, table, candidate - when)
            when = candidate
            denominator = kernel_mass(max(when, 1.0), mass_coefficients)
            value = state.sum() / denominator
            if value < lower or value > upper:
                strict = False
            forward, total = _feedback(value, parameters)
            draw = np.random.random() * bound
            proposals += 1
            if draw < total:
                jump = 1 if draw < forward else -1
                for mode in range(state.size):
                    state[mode] += jump * weights[mode]
                accepted += 1
                value = state.sum() / denominator
                if value < lower or value > upper:
                    strict = False
            candidate = when + _exp_wait(bound)

        _decay_step(state, decay, table, next_grid - when)
        when = next_grid
        value = memory(state, when, mass_coefficients)
        samples += 1
        if value < lower or value > upper:
            out_count += 1
            strict = False
        if next_grid >= end - 1e-12:
            break
        next_grid += step

    return proposals, accepted, strict, out_count, samples, when


@njit(nogil=True)
def parent_path(seed, t0, decay, weights, table, mass_coefficients, parameters, j1, a1):
    np.random.seed(seed)
    start = t0 / 2.0
    state, points = _frozen_tail(start, decay, weights, (a1 + j1) / 2, (a1 - j1) / 2)
    initial = memory(state, start, mass_coefficients)
    proposals, accepted, kept, reached = natural(
        state, start, t0, decay, weights, table, mass_coefficients, parameters,
        j1 - RADIUS, j1 + RADIUS,
    )
    return state, points, proposals, accepted, kept, initial, reached


@njit(nogil=True)
def timed_parent_path(seed, t0, decay, weights, table, mass_coefficients,
                      parameters, j1, a1, step):
    np.random.seed(seed)
    start = t0 / 2.0
    state, points = _frozen_tail(start, decay, weights, (a1 + j1) / 2, (a1 - j1) / 2)
    initial = memory(state, start, mass_coefficients)
    proposals, accepted, strict, out_count, samples, reached = natural_timed(
        state, start, t0, decay, weights, table, mass_coefficients, parameters,
        j1 - RADIUS, j1 + RADIUS, step,
    )
    return state, points, proposals, accepted, strict, out_count, samples, initial, reached


@njit(nogil=True)
def pulse_path(seed, initial_state, t0, length, decay, weights, table, mass_coefficients,
               parameters, fc, ac):
    np.random.seed(seed)
    state = initial_state.copy()
    additions, points = _frozen_tail(length, decay, weights, (ac + fc) / 2, (ac - fc) / 2)
    advance(state, decay, length)
    state += additions
    release = t0 + length
    end10 = t0 + min(t0, 10 * length)
    end100 = t0 + min(t0, 100 * length)
    phi_release = memory(state, release, mass_coefficients)
    proposals10, accepted10, _, _ = natural(
        state, release, end10, decay, weights, table, mass_coefficients, parameters,
        -math.inf, math.inf,
    )
    phi10 = memory(state, end10, mass_coefficients)
    proposals100, accepted100, _, _ = natural(
        state, end10, end100, decay, weights, table, mass_coefficients, parameters,
        -math.inf, math.inf,
    )
    return (phi_release, phi10, memory(state, end100, mass_coefficients), points,
            proposals10 + proposals100, accepted10 + accepted100)


def parameters_for(model):
    return np.array([model["s"], model["xc"], 1 / model["sigma_b"]**2,
                     model["a"]["a0_multiplier"], model["a"]["constant"],
                     model["thinning_bound"]])


def cell_key(cell):
    return f"{cell['variant']}/{cell['t0']}"


def task_rows(cell, model, parameters, seed, rep, kernel):
    t0 = cell["t0"]
    parent_seed = seed + cell["seed_index"] * 1_000_000 + 100 * rep
    decay, weights, table, mass_coefficients = kernel
    j1, _, j2 = model["roots"]
    mc = model["mc"]
    start = time.thread_time()
    filter_mode = cell.get("filter_mode", "strict")
    monitor_step = float(cell.get("monitor_step", N1_MONITOR))
    epsilon = float(cell.get("epsilon", 0.0))
    state, points, proposals, accepted, strict_kept, out_count, out_samples, initial, reached = timed_parent_path(
        parent_seed, float(t0), decay, weights, table, mass_coefficients,
        parameters, j1, model["a_j1"], monitor_step,
    )
    phi_out = out_count / out_samples if out_samples else 1.0
    kept = strict_kept if filter_mode == "strict" else phi_out <= epsilon
    parent = {
        "variant": cell["variant"], "q": cell["q"], "t0": t0, "rep": rep, "parent_seed": parent_seed,
        "radius": RADIUS, "phi_at_check_start": float(initial),
        "kept": bool(kept), "strict_kept": bool(strict_kept),
        "filter_mode": filter_mode, "epsilon": epsilon,
        "phi_out_fraction": float(phi_out), "out_count": out_count, "out_samples": out_samples,
        "monitor_step": monitor_step, "before_check_start_frozen_points": points,
        "proposals": proposals, "accepted": accepted, "last_monitor_time": reached,
        "phi_last": float(memory(state, reached, mass_coefficients)),
        "cpu_seconds": time.thread_time() - start,
    }
    arms = []
    if not kept:
        return {"parent": parent, "arms": arms}
    for arm_index, length in enumerate(cell["lengths"], 1):
        started = time.thread_time()
        arm_seed = parent_seed + cell.get("arm_seed_offset", 0) + arm_index
        phi_release, phi10, phi100, points, proposals, accepted = pulse_path(
            arm_seed, state, float(t0), float(length), decay, weights, table, mass_coefficients,
            parameters, model["f_mc"], model["a_mc"],
        )
        midpoint = (j1 + j2) / 2
        arms.append({
            "ell": length, "arm_seed": arm_seed, "phi_release": phi_release,
            "phi10": phi10, "phi100": phi100, "mc10": int(phi10 > mc), "mc100": int(phi100 > mc),
            "near10": int(phi10 > midpoint), "near100": int(phi100 > midpoint),
            "frozen_points": points, "proposals": proposals, "accepted": accepted,
            "cpu_seconds": time.thread_time() - started,
        })
    return {"parent": parent, "arms": arms}


def summarize_run(batches, config):
    result = {}
    for batch in batches:
        key = batch["cell"]
        rates = result.setdefault(key, dict(attempted=0, kept=0, arms=0, proposals=0,
                                           frozen_points=0, wall_seconds=0.0, work_seconds=0.0,
                                            work_cpu_seconds=0.0, parent_cost=0.0, arm_cost=0.0))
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
    return {
        "config": config, "cells": result, "batches": len(batches),
        "wall_seconds": sum(b["wall_seconds"] for b in batches),
        "work_seconds": sum(b["work_seconds"] for b in batches),
        "work_cpu_seconds": sum(b["work_cpu_seconds"] for b in batches),
        "compiled_seconds": sum(b["compile_seconds"] for b in batches),
        "start_utc": batches[0]["start_utc"], "end_utc": batches[-1]["end_utc"],
    }


def ensure_budget(config):
    assert config["workers"] == WORKERS
    for cell in config["cells"]:
        kernel = load_json(HERE / f"kernel_q{cell['q']:g}.json")
        assert 2 * cell["t0"] <= kernel["age_limit"]
        assert len(cell["lengths"]) <= 30 and 0 < min(cell["lengths"]) <= max(cell["lengths"]) <= cell["t0"]
    block = config["block"]
    if block in ROUND7_CAP and config["stage"] != "pilot":
        trial = load_json(HERE / f"{block.lower().replace('p3', 'single_minimum')}_pilot_run.json")
        assert trial["last_invocation"]["wall_seconds"] <= 300
        assert max(c["t0"] for c in trial["config"]["cells"]) == 1_000_000
        assert all(cell_key(c) in trial["cells"] for c in config["cells"])
        prior = 0
        if config["stage"] == "refine_p3":
            prior = load_json(HERE / "single_minimum_config.json")["estimate_seconds"]
        assert 0 < config["estimate_seconds"] <= ROUND7_CAP[block] - prior
        if block in ("P1", "P2"):
            p0 = load_json(HERE / "p0_formal_results.json")
            assert p0["p0_checks"] and all(check["passed"] for check in p0["p0_checks"])
    if config["stage"] in ("formal", "refine"):
        total_estimate = config["estimate_seconds"] + config.get("prior_estimate_seconds", 0)
        assert 0 < total_estimate <= FORMAL_CAP[config["block"]]
        trials = [load_json(HERE / name) for name in config["pilot_runs"]]
        available = {key for trial in trials for key in trial["cells"]}
        assert sum(trial["last_invocation"]["wall_seconds"] for trial in trials) <= 300
        assert max(c["t0"] for trial in trials for c in trial["config"]["cells"]) == 1_000_000
        assert all(cell_key(cell) in available for cell in config["cells"])


def simulate(config_path, prefix):
    started = time.perf_counter()
    cpu_start = time.process_time()
    start_utc = utc()
    config = load_json(config_path)
    ensure_budget(config)
    design = load_json(HERE / "model_design.json")
    models = design["E3"] | design["E2"]
    output = HERE / f"{prefix}_paths.jsonl"
    summary_path = HERE / f"{prefix}_run.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)
    batches = load_rows(output) if output.exists() else []
    done = {(batch["cell"], row["parent"]["rep"])
            for batch in batches for row in batch["paths"]}
    kernels = {}
    for q in {c["q"] for c in config["cells"]}:
        decay, weights, mass_coefficients = load_kernel(q)
        kernels[q] = (decay, weights, decay_table(decay), mass_coefficients)
    model = models["baseline"]
    kernel = kernels[config["cells"][0]["q"]]
    params = parameters_for(model)
    state, *_ = parent_path(631600001, 2.0, *kernel, params, model["roots"][0], model["a_j1"])
    pulse_path(631600002, state, 2.0, 1.0, *kernel, params, model["f_mc"], model["a_mc"])
    compile_seconds = time.perf_counter() - started
    workers = config["workers"]
    completed_now = 0
    with output.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        for cell in config["cells"]:
            key = cell_key(cell)
            kernel = kernels[cell["q"]]
            model = models[cell["model"]]
            params = parameters_for(model)
            remaining = [rep for rep in range(cell["repeats"]) if (key, rep) not in done]
            cell_start = time.perf_counter()
            count = 0
            kept = 0
            for offset in range(0, len(remaining), workers):
                batch_started = time.perf_counter()
                batch_utc = utc()
                batch_cpu_start = time.process_time()
                reps = remaining[offset:offset + workers]
                tasks = [pool.submit(task_rows, cell, model, params, config["seed"], rep, kernel)
                         for rep in reps]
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
                count += len(paths)
                kept += sum(row["parent"]["kept"] for row in paths)
            print(f"{utc()} {key} {kept}/{count} kept, {time.perf_counter() - cell_start:.2f}s", flush=True)
    summary = summarize_run(batches, config)
    summary["last_invocation"] = dict(start_utc=start_utc, **elapsed_record(started, cpu_start))
    save_json(summary_path, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("prefix")
    args = parser.parse_args()
    simulate(args.config, args.prefix)


if __name__ == "__main__":
    main()
