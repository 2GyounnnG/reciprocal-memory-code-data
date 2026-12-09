#!/usr/bin/env python3
"""Round 3 KMC, deterministic growth predictions, and timed runs."""

import argparse
import csv
import json
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import brentq, minimize_scalar
from scipy.special import exp1

from kernel import _advance, _rate_pair, fit_exponential_modes, validate_exact_vs_modes


HERE = Path(__file__).resolve().parent
KERNEL_MAX_AGE = 20_000_000
TUBE = 1.0
N1_MONITOR = 0.25
DELAY = 8.0
RADII = np.array([0.6, 0.8, 1.0])
N2_RESOLUTION = 0.04
GROWTH_WINDOW = 12.0
SAMPLE_COUNT = 97
N1_TIMES = (10_000, 30_000, 100_000, 300_000, 1_000_000)
N2_TIMES = (10_000, 100_000, 1_000_000, 10_000_000)
MODELS = {
    "asym_g2": (1.2, 1.0, 2.0, -2.200990846067747, -0.17057330774603482,
                2.8708960804583596, 0.9558985287437018),
    "sym_g1p5": (1.0, 1.0, 1.5, -1.445089815722691, 0.0, 1.445089815722691, None),
    "sym_g2": (1.0, 1.0, 2.0, -2.2879814091538915, 0.0,
               2.2879814091538915, 0.919988438160412),
    "sym_g3": (1.0, 1.0, 3.0, -4.25572108327898, 0.0, 4.25572108327898, None),
}


def utc():
    return subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], text=True).strip()


def save_json(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def save_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def local_slope(phi, a, b, gain):
    fwd, back = _rate_pair.py_func(phi, a, b, gain)
    return (fwd + back) * (gain / 2) * (1 - math.tanh(phi)**2)


@njit(inline="always")
def _bound(a, b, gain):
    factor = math.exp(abs(gain) / 2)
    return max(a * factor + b / factor, a / factor + b * factor)


@njit(inline="always")
def _exp_wait(rate):
    # 1 - U lies in (0,1] for the Numba RNG.
    return -math.log1p(-np.random.random()) / rate


@njit(inline="always")
def _memory(state, when, offset=0.0):
    return state.sum() / (math.log1p(max(when, 1.0)) - offset)


@njit(inline="always")
def _add_jump(state, jump, weights):
    for mode in range(state.size):
        state[mode] += jump * weights[mode]


@njit(nogil=True)
def _frozen_tail(duration, age, decay, weights, forward, backward):
    """Draw the accepted points of a constant-rate thinning law in reverse time."""
    state = np.zeros_like(weights)
    total = forward + backward
    sign_cut = forward / total
    points = 0
    while True:
        age += _exp_wait(total)
        if age >= duration:
            break
        jump = 1 if np.random.random() < sign_cut else -1
        # Sorted decays: omitted terms are bounded by exp(-64) times the weights.
        for mode in range(state.size):
            exponent = decay[mode] * age
            if exponent > 64.0:
                break
            state[mode] += jump * math.exp(-exponent)
        points += 1
    return state * weights, points


@njit(nogil=True)
def _natural(state, start, end, decay, weights, a, b, gain, centre, radius, events, marks):
    """Bounded-rate thinning, with optional tube checks or recording accepted events."""
    bound = _bound(a, b, gain)
    monitor = radius > 0
    record = events.size > 0
    when = start
    next_check = min(start + N1_MONITOR, end) if monitor else end
    proposals = 0
    accepted = 0
    if monitor and abs(_memory(state, when) - centre) > radius:
        return proposals, accepted, False, events, marks
    candidate = when + _exp_wait(bound)
    while when < end:
        if candidate >= next_check:
            _advance(state, decay, next_check - when)
            when = next_check
            if monitor and abs(_memory(state, when) - centre) > radius:
                return proposals, accepted, False, events, marks
            next_check = min(when + N1_MONITOR, end) if monitor else end
            continue
        _advance(state, decay, candidate - when)
        when = candidate
        denominator = math.log1p(max(when, 1.0))
        value = state.sum() / denominator
        if monitor and abs(value - centre) > radius:
            return proposals, accepted, False, events, marks
        forward, backward = _rate_pair(value, a, b, gain)
        draw = np.random.random() * bound
        proposals += 1
        if draw < forward + backward:
            jump = 1 if draw < forward else -1
            _add_jump(state, jump, weights)
            if record:
                if accepted == events.size:
                    grown_events = np.empty(2 * events.size)
                    grown_marks = np.empty(2 * marks.size, dtype=np.int8)
                    grown_events[:accepted] = events
                    grown_marks[:accepted] = marks
                    events = grown_events
                    marks = grown_marks
                events[accepted] = when
                marks[accepted] = jump
            accepted += 1
            if monitor and abs(state.sum() / denominator - centre) > radius:
                return proposals, accepted, False, events, marks
        candidate = when + _exp_wait(bound)
    return proposals, accepted, True, events, marks


@njit(nogil=True)
def n1_parent(seed, t0, start_fraction, decay, weights, a, b, gain, j1):
    np.random.seed(seed)
    freeze_end = t0 * start_fraction
    forward, backward = _rate_pair(j1, a, b, gain)
    state, points = _frozen_tail(freeze_end, 0.0, decay, weights, forward, backward)
    initial_phi = _memory(state, freeze_end)
    proposals, accepted, kept, _, _ = _natural(
        state, freeze_end, t0, decay, weights, a, b, gain, j1, TUBE,
        np.empty(0), np.empty(0, dtype=np.int8),
    )
    return state, points, proposals, accepted, kept, initial_phi


@njit(nogil=True)
def n1_arm(seed, initial_state, t0, length, decay, weights, a, b, gain, mc):
    np.random.seed(seed)
    state = initial_state.copy()
    forward, backward = _rate_pair(mc, a, b, gain)
    additions, points = _frozen_tail(length, 0.0, decay, weights, forward, backward)
    _advance(state, decay, length)
    state += additions
    release = t0 + length
    end10 = t0 + min(t0, 10 * length)
    end100 = t0 + min(t0, 100 * length)
    no_events, no_marks = np.empty(0), np.empty(0, dtype=np.int8)
    release_phi = _memory(state, release)
    p10, a10, _, _, _ = _natural(
        state, release, end10, decay, weights, a, b, gain, 0.0, 0.0, no_events, no_marks,
    )
    phi10 = _memory(state, end10)
    p100, a100, _, _, _ = _natural(
        state, end10, end100, decay, weights, a, b, gain, 0.0, 0.0, no_events, no_marks,
    )
    return release_phi, phi10, _memory(state, end100), points, p10 + p100, a10 + a100


@njit
def _range_bound(state, decay, start, end, offset):
    """Bounds between points: each signed normalized mode moves towards zero."""
    denom_left = math.log1p(start) - offset
    denom_right = math.log1p(end) - offset
    lo, hi = 0.0, 0.0
    for mode in range(state.size):
        left = state[mode] / denom_left
        right = state[mode] * math.exp(-decay[mode] * (end - start)) / denom_right
        lo += min(left, right)
        hi += max(left, right)
    return lo, hi


@njit
def _track_delayed(old, pending_times, pending_marks, t, lags, decay, delayed_weights, ju):
    exits = np.full(RADII.size, np.nan)
    sides = np.zeros(RADII.size, dtype=np.int8)
    samples = np.empty(lags.size)
    offset = math.log1p(DELAY)
    when = t
    event = 0
    sample = 0
    next_radius = 0
    while sample < lags.size:
        next_sample = t + lags[sample]
        next_event = pending_times[event] + DELAY if event < pending_times.size else math.inf
        stop = min(next_sample, next_event)
        if next_radius < RADII.size and stop - when > N2_RESOLUTION:
            lo, hi = _range_bound(old, decay, when, stop, offset)
            radius = RADII[next_radius]
            if lo < ju - radius or hi > ju + radius:
                # Unsafe gaps use a mesh <= 0.04; safe gaps provably contain no crossing.
                stop = when + N2_RESOLUTION
        _advance(old, decay, stop - when)
        when = stop
        value = _memory(old, when, offset)
        while next_radius < RADII.size and abs(value - ju) > RADII[next_radius]:
            exits[next_radius] = when - t
            sides[next_radius] = -1 if value < ju else 1
            next_radius += 1
        if when == next_event:
            _add_jump(old, pending_marks[event], delayed_weights)
            event += 1
            value = _memory(old, when, offset)
            while next_radius < RADII.size and abs(value - ju) > RADII[next_radius]:
                exits[next_radius] = when - t
                sides[next_radius] = -1 if value < ju else 1
                next_radius += 1
        if when == next_sample:
            samples[sample] = value
            sample += 1
    return samples, exits, sides


@njit(nogil=True)
def n2_path(seed, release_seed, t, lags, decay, weights, a, b, gain, ju):
    np.random.seed(seed)
    rate_plus, rate_minus = _rate_pair(ju, a, b, gain)
    # Generate ages beyond the observation delay separately from recent ages.
    old, points = _frozen_tail(t, DELAY, decay, weights, rate_plus, rate_minus)
    state = old.copy()
    capacity = max(64, int((rate_plus + rate_minus) * lags[-1] * 1.5) + 128)
    times = np.empty(capacity)
    marks = np.empty(capacity, dtype=np.int8)
    count = 0
    age = 0.0
    while True:
        age += _exp_wait(rate_plus + rate_minus)
        if age >= DELAY:
            break
        if count == times.size:
            new_times = np.empty(2 * times.size)
            new_marks = np.empty(2 * marks.size, dtype=np.int8)
            new_times[:count] = times
            new_marks[:count] = marks
            times = new_times
            marks = new_marks
        jump = 1 if np.random.random() * (rate_plus + rate_minus) < rate_plus else -1
        times[count] = t - age
        marks[count] = jump
        count += 1
        for mode in range(state.size):
            state[mode] += jump * weights[mode] * math.exp(-decay[mode] * age)
    # Reverse the near prehistory into chronological order for delayed monitoring.
    times[:count] = times[:count][::-1].copy()
    marks[:count] = marks[:count][::-1].copy()
    raw_at_release = _memory(state, t)
    np.random.seed(release_seed)
    if count == times.size:
        times = np.concatenate((times, np.empty(64)))
        marks = np.concatenate((marks, np.empty(64, dtype=np.int8)))
    proposals, accepted, _, added_times, added_marks = _natural(
        state, t, t + lags[-1], decay, weights, a, b, gain, 0.0, 0.0,
        times[count:], marks[count:],
    )
    if added_times.size != times.size - count:
        times = np.concatenate((times[:count], added_times[:accepted]))
        marks = np.concatenate((marks[:count], added_marks[:accepted]))
    samples, exits, sides = _track_delayed(
        old, times[:count + accepted], marks[:count + accepted], t, lags,
        decay, weights * np.exp(-decay * DELAY), ju,
    )
    return raw_at_release, samples, exits, sides, points + count, proposals, accepted


def prediction(model, hold, decay, weights, dense_initial=False):
    a, b, gain, _, ju, _, _ = MODELS[model]
    norm = math.log1p(hold)
    slope = local_slope(ju, a, b, gain)
    variance_rate = sum(_rate_pair.py_func(ju, a, b, gain))
    growth = brentq(lambda rate: math.exp(rate) * exp1(rate) - norm / slope, 1e-14, 1,
                    xtol=1e-15)
    mode_projection = norm / (norm - math.log1p(DELAY))
    mode_projection *= exp1((1 + DELAY) * growth) / exp1(growth)
    lags = np.linspace(0, GROWTH_WINDOW / growth, SAMPLE_COUNT)
    if dense_initial:
        early_lags = np.linspace(0, lags[8], 49, endpoint=False)
        lags = np.r_[early_lags, lags[8:]]

    # Finite-time covariance under the frozen-normalization, linearized 32-mode model.
    # Use sqrt(weight) to symmetrize the rank-one feedback matrix.
    root_w = np.sqrt(weights)
    drift = -np.diag(decay) + (slope / norm) * np.outer(root_w, root_w)
    rates, axes = np.linalg.eigh(drift)
    decay_sum = decay[:, None] + decay[None, :]
    eigen_sum = rates[:, None] + rates[None, :]
    noise_loading = axes.T @ root_w
    obs_loading = axes.T @ (root_w * np.exp(-decay * DELAY))
    initial_cov = variance_rate * np.outer(root_w, root_w)
    initial_cov *= -np.expm1(-decay_sum * hold) / decay_sum
    projected_cov = axes.T @ initial_cov @ axes
    noise_cov = variance_rate * np.outer(noise_loading, noise_loading)
    norm_tail = norm - math.log1p(DELAY)
    variances = []
    for lag in lags:
        if lag < DELAY:
            total = math.log1p(hold + lag) - math.log1p(DELAY)
            variances.append(variance_rate * (1 / (1 + DELAY) - 1 / (1 + hold + lag)) / total**2)
            continue
        aged = lag - DELAY
        exponential = np.exp(eigen_sum * aged)
        integral = np.divide(
            np.expm1(eigen_sum * aged), eigen_sum,
            out=np.full_like(eigen_sum, aged), where=eigen_sum != 0,
        )
        cov = projected_cov * exponential + noise_cov * integral
        variances.append(float(obs_loading @ cov @ obs_loading / norm_tail**2))
    return {
        "hold": hold, "local_slope": slope, "exponent": 1 / slope,
        "lambda_pred": growth, "lambda_modes": float(rates[-1]),
        "mode_projection": mode_projection, "lag": lags.tolist(),
        "linear_variance": variances,
    }


def validations(decay, weights, kernel_error):
    kernel_by_limit = {}
    for limit in (1000, 100_000, 1_000_000, 2_000_000, 10_000_000, KERNEL_MAX_AGE):
        ages = np.r_[0.0, np.geomspace(1e-7, limit, 60_000)]
        error = abs((np.exp(-ages[:, None] * decay) @ weights) * (1 + ages) - 1)
        kernel_by_limit[str(limit)] = float(np.max(error))
    rows = []
    # Same exact marked event history is evaluated with both kernels.
    for seed in range(83011001, 83011009):
        count, proposals, error, peak, delayed_error = validate_exact_vs_modes(
            seed, 1000.0, decay, weights, 1.2, 1.0, 2.0, DELAY,
        )
        rows.append(dict(seed=seed, T=1000, accepted=count, proposals=proposals,
                         raw_max_abs_error=error, raw_max_abs_exact=peak,
                         smooth_max_abs_error=delayed_error))
    slope_checks = {}
    for model in ("asym_g2", "sym_g2"):
        a, b, gain, j1, *_ = MODELS[model]
        optimum = minimize_scalar(lambda x: -local_slope(x, a, b, gain),
                                  method="bounded", bounds=(j1 - TUBE, j1 + TUBE))
        locations = (j1 - TUBE, optimum.x, j1 + TUBE)
        location = max(locations, key=lambda x: local_slope(x, a, b, gain))
        grid = np.linspace(j1 - TUBE, j1 + TUBE, 200_001)
        values = (gain / 2) * (1 - np.tanh(grid)**2) * (
            a * np.exp(gain * np.tanh(grid) / 2) + b * np.exp(-gain * np.tanh(grid) / 2))
        slope_checks[model] = dict(tube=[j1 - TUBE, j1 + TUBE], argmax=location,
                                   max_slope=local_slope(location, a, b, gain),
                                   grid_max=float(np.max(values)))
        assert slope_checks[model]["max_slope"] < 1
    save_json(HERE / "validation.json", dict(
        recorded_utc=utc(), kernel_tmax=KERNEL_MAX_AGE, kernel_modes=decay.size,
        fit_check_relative_error=kernel_error, relative_error_grid=kernel_by_limit,
        kernel_decay=decay.tolist(), kernel_weights=weights.tolist(),
        exact_history_max_abs_error=max(row["raw_max_abs_error"] for row in rows),
        exact_delayed_max_abs_error=max(row["smooth_max_abs_error"] for row in rows),
        inverse_log=1 / math.log(1000), basin_slopes=slope_checks,
    ))
    save_csv(HERE / "validation_exact.csv", rows)
    save_json(HERE / "n2_prediction.json", {
        "utc": utc(), "delay": DELAY, "n2_resolution": N2_RESOLUTION,
        "radii": RADII.tolist(), "cells": {
            model: {str(t): prediction(model, t, decay, weights) for t in N2_TIMES}
            for model in MODELS
        },
    })


def n1_rows(task, config, decay, weights):
    t0, rep = task
    started = time.thread_time()
    model = config["model"]
    a, b, gain, j1, _, j2, mc = MODELS[model]
    seed = config["seed"] + N1_TIMES.index(t0) * 1_000_000 + rep * 100
    state, points, proposals, accepted, kept, phi_at_check = n1_parent(
        seed, float(t0), config["start_fraction"], decay, weights, a, b, gain, j1,
    )
    parent_cpu = time.thread_time() - started
    parent = dict(model=model, t0=t0, rep=rep, parent_seed=seed, kept=int(kept),
                  check_start=t0 * config["start_fraction"], phi_at_check=phi_at_check,
                  phi_at_t0=_memory(state, float(t0)) if kept else "",
                  frozen_points=points, proposals=proposals, accepted=accepted,
                  cpu_seconds=parent_cpu)
    arms = []
    if kept:
        for index, length in enumerate(config["lengths"][str(t0)]):
            arm_started = time.thread_time()
            arm_seed = seed + config.get("arm_seed_offset", 0) + index + 1
            release, phi10, phi100, points, proposals, accepted = n1_arm(
                arm_seed, state, float(t0), float(length), decay, weights, a, b, gain, mc,
            )
            midpoint = (j1 + j2) / 2
            arms.append(dict(model=model, t0=t0, rep=rep, parent_seed=seed, arm_seed=arm_seed,
                             ell=length, release_phi=release, phi10=phi10, phi100=phi100,
                             mc10=int(phi10 > mc), mc100=int(phi100 > mc),
                             near10=int(phi10 > midpoint), near100=int(phi100 > midpoint),
                             frozen_points=points, proposals=proposals, accepted=accepted,
                             cpu_seconds=time.thread_time() - arm_started))
    return parent, arms


def n2_row(task, config, decay, weights, predicted):
    model, hold, rep = task
    started = time.thread_time()
    model_index = list(MODELS).index(model)
    seed = config["seed"] + model_index * 1_000_000 + N2_TIMES.index(hold) * 10_000 + rep * 2
    a, b, gain, j1, ju, j2, _ = MODELS[model]
    lags = np.array(predicted[model][str(hold)]["lag"])
    raw, samples, exits, sides, points, proposals, accepted = n2_path(
        seed, seed + 1, float(hold), lags, decay, weights, a, b, gain, ju,
    )
    row = dict(model=model, hold=hold, rep=rep, parent_seed=seed, release_seed=seed + 1,
               ju=ju, raw_at_release=raw, horizon=lags[-1], frozen_points=points,
               proposals=proposals, accepted=accepted, cpu_seconds=time.thread_time() - started)
    for radius, exit_time, side in zip(RADII, exits, sides):
        row[f"time_{radius}"] = exit_time if np.isfinite(exit_time) else lags[-1]
        row[f"censored_{radius}"] = int(not np.isfinite(exit_time))
        row[f"first_side_{radius}"] = side
    row["terminal_nearest"] = -1 if abs(samples[-1] - j1) < abs(samples[-1] - j2) else 1
    row["terminal_in_low"] = int(abs(samples[-1] - j1) < 0.3)
    row["terminal_in_high"] = int(abs(samples[-1] - j2) < 0.3)
    for index, sample in enumerate(samples):
        row[f"smooth_{index}"] = sample
    return row


def run(experiment, config_path, prefix, workers, started, started_cpu, started_utc):
    config = json.loads(config_path.read_text())
    rep_start = config.get("rep_start", 0)
    output = HERE / prefix
    log_path = output.with_name(output.name + "_run.json")
    if log_path.exists():
        raise FileExistsError(log_path)
    counts = {int(key): number for key, number in config["repeats"].items()}
    if config["stage"] == "formal":
        if config["estimate_seconds"] > 600:
            raise ValueError("This formal grid exceeds the 600 s wall-time budget.")
        trial = json.loads((HERE / config["pilot_run"].replace("n1_fine_pilot", "fine_pilot").replace("n1_refine_pilot", "refinement_pilot")).read_text())
        trial_times = set(map(int, trial["config"]["repeats"]))
        if not set(counts) <= trial_times or trial["workers"] != workers:
            raise ValueError("No matching pilot for the largest time.")
    validated = json.loads((HERE / "validation.json").read_text())
    decay = np.array(validated["kernel_decay"])
    weights = np.array(validated["kernel_weights"])
    if experiment == "n1":
        # Compile once without attempting a trial parent or an arm on another seed.
        signature = tuple(map(float, MODELS[config["model"]][:4]))
        state, *_ = n1_parent(1, 2.0, 0.5, decay, weights, *signature)
        n1_arm(2, state, 2.0, 1.0, decay, weights, *MODELS[config["model"]][:3],
               float(MODELS[config["model"]][-1]))
        tasks = [(t, rep) for t in sorted(counts, reverse=True)
                 for rep in range(rep_start, rep_start + counts[t])]
        do_task = lambda task: n1_rows(task, config, decay, weights)
    else:
        pred_name = config.get("prediction_file", "n2_prediction.json")
        predicted = json.loads((HERE / pred_name).read_text())["cells"]
        n2_path(1, 2, 10.0, np.array([0.0, 1.0]), decay, weights, 1.2, 1.0, 2.0, 0.0)
        tasks = [(model, t, rep) for t in sorted(counts, reverse=True)
                 for rep, model in product(range(rep_start, rep_start + counts[t]), MODELS)]
        do_task = lambda task: n2_row(task, config, decay, weights, predicted)
    warmup_seconds = time.perf_counter() - started
    work_cpu_start = time.process_time()
    work_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(do_task, tasks))
    work_seconds = time.perf_counter() - work_start
    work_cpu_seconds = time.process_time() - work_cpu_start
    if experiment == "n1":
        parents = [parent for parent, _ in rows]
        arms = [arm for _, group in rows for arm in group]
        save_csv(output.with_name(output.name + "_parents.csv"), parents)
        if arms:
            save_csv(output.with_name(output.name + "_arms.csv"), arms)
        rows = parents + arms
        cells = {}
        for t in counts:
            cohort = [p for p in parents if p["t0"] == t]
            branches = [p for p in arms if p["t0"] == t]
            cells[str(t)] = {
                "attempted": len(cohort), "kept": sum(p["kept"] for p in cohort),
                "parent_cpu_seconds": sum(p["cpu_seconds"] for p in cohort),
                "arm_cpu_seconds": sum(p["cpu_seconds"] for p in branches),
                "arms": len(branches),
            }
    else:
        save_csv(output.with_name(output.name + "_raw.csv"), rows)
        cells = {}
        for model in MODELS:
            for t in counts:
                group = [p for p in rows if p["hold"] == t and p["model"] == model]
                cells[f"{model}/{t}"] = dict(repeats=len(group),
                                             cpu_seconds=sum(p["cpu_seconds"] for p in group))
    wall = time.perf_counter() - started
    cpu = time.process_time() - started_cpu
    proposals = sum(row["proposals"] for row in rows)
    frozen_points = sum(row["frozen_points"] for row in rows)
    stamp = dict(
        experiment=experiment, file_prefix=prefix, start_utc=started_utc, end_utc=utc(),
        config=config, workers=workers, wall_seconds=wall, process_cpu_seconds=cpu,
        work_seconds=work_seconds, warmup_seconds=warmup_seconds,
        work_cpu_seconds=work_cpu_seconds, average_active_cores=work_cpu_seconds / work_seconds,
        proposals=proposals, frozen_points=frozen_points,
        proposals_per_work_second=proposals / work_seconds,
        frozen_points_per_work_second=frozen_points / work_seconds,
        total_points_per_work_second=(proposals + frozen_points) / work_seconds,
        cells=cells,
    )
    save_json(log_path, stamp)
    print(json.dumps({key: stamp[key] for key in (
        "experiment", "file_prefix", "start_utc", "end_utc", "workers", "wall_seconds",
        "work_seconds", "average_active_cores", "proposals_per_work_second",
        "frozen_points_per_work_second", "total_points_per_work_second", "cells",
    )}, indent=2))


def main():
    started = time.perf_counter()
    started_cpu = time.process_time()
    started_utc = utc()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("validate", "predict-dense", "n1", "n2"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--prefix")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.experiment == "validate":
        decay, weights, error = fit_exponential_modes(KERNEL_MAX_AGE)
        validations(decay, weights, error)
        return
    if args.experiment == "predict-dense":
        validated = json.loads((HERE / "validation.json").read_text())
        decay, weights = np.array(validated["kernel_decay"]), np.array(validated["kernel_weights"])
        hold = N2_TIMES[0]
        save_json(HERE / "n2_dense_prediction.json", {
            "utc": utc(), "delay": DELAY, "n2_resolution": N2_RESOLUTION,
            "radii": RADII.tolist(),
            "cells": {model: {str(hold): prediction(model, hold, decay, weights, dense_initial=True)}
                      for model in MODELS},
        })
        return
    run(args.experiment, args.config, args.prefix, args.workers, started, started_cpu, started_utc)


if __name__ == "__main__":
    main()
