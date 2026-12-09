#!/usr/bin/env python3
"""Fit the round 3 curves and resample complete parent histories."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from statistics_common import wilson


HERE = Path(__file__).resolve().parent
BOOTSTRAP_SEED = 83061208
REPEATS = 1000
ENDPOINTS = ("mc10", "mc100", "near10", "near100")
RADII = (0.6, 0.8, 1.0)


def load_csv(prefix, suffix):
    with (HERE / f"{prefix}_{suffix}.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def proportion(count, n):
    return {
        "count": int(count), "n": int(n), "fraction": float(count / n) if n else None,
        "wilson95": wilson(count, n),
    }


def stat(point, draws):
    available = np.asarray(draws, dtype=float)
    available = available[np.isfinite(available)]
    value = float(point) if point is not None and np.isfinite(point) else None
    interval = np.quantile(available, [0.025, 0.975]).tolist() if available.size and value is not None else None
    return {"value": value, "ci95": interval, "bootstrap_valid": int(available.size)}


def logistic(x, hits, n):
    """Return log ell50 and slope on log ell, or NaN when not identified."""
    failures = np.flatnonzero(hits < n)
    successes = np.flatnonzero(hits)
    if not len(successes) or not len(failures) or failures[-1] <= successes[0]:
        return np.nan, np.nan
    centre = x.mean()
    scale = np.ptp(x)
    z = (x - centre) / scale
    design = np.array([np.ones_like(z), z])

    def objective(beta):
        linear = beta @ design
        value = hits @ np.logaddexp(0.0, -linear) + (n - hits) @ np.logaddexp(0.0, linear)
        gradient = design @ (n * expit(linear) - hits)
        return value, gradient

    fit = minimize(objective, [0.0, 10.0], jac=True, method="L-BFGS-B",
                   bounds=[(None, None), (1e-8, None)], options={"ftol": 1e-13})
    intercept, slope = fit.x
    if not fit.success or slope <= 1e-7:
        return np.nan, np.nan
    return centre - scale * intercept / slope, slope / scale


def slopes(times, point, bootstrap):
    if not np.all(np.isfinite(point)):
        return None
    log_t = np.log(times)
    centred = log_t - log_t.mean()
    weights = centred / (centred @ centred)
    return {
        "overall": stat(point @ weights, bootstrap @ weights),
        "adjacent": [
            {"times": [int(times[i]), int(times[i + 1])],
             **stat((point[i + 1] - point[i]) / scale,
                    (bootstrap[:, i + 1] - bootstrap[:, i]) / scale)}
            for i, scale in enumerate(np.diff(log_t))
        ],
    }


def fixed_exponents(times, point, boot):
    valid = boot[np.all(np.isfinite(boot), axis=1)]
    if not np.all(np.isfinite(point)) or len(valid) < 20:
        return []
    variance = valid.var(axis=0, ddof=1)
    if np.any(variance <= 0):
        return []
    weights = 1 / variance

    def residual_sum(vector):
        deviation = vector - np.average(vector, weights=weights, axis=-1)[..., None]
        return np.sum(weights * deviation**2, axis=-1)

    null = residual_sum(valid - point)
    log_times = np.log(times / times[0])
    results = []
    for candidate in (0.65, 0.743, 0.85):
        offsets = point - candidate * log_times
        score = residual_sum(offsets)
        results.append({
            "exponent": candidate, "weighted_lack_of_fit": float(score),
            "ell50_at_first_time": float(np.exp(np.average(offsets, weights=weights))),
            "bootstrap_p": float((1 + np.sum(null >= score)) / (1 + len(null))),
            "bootstrap_draws": len(null),
        })
    return results


def summarize_n1(prefixes, rng, refinement_prefix=None):
    parents = [row for prefix in prefixes for row in load_csv(prefix, "parents")]
    arms = [row for prefix in prefixes for row in load_csv(prefix, "arms")]
    if len({row["parent_seed"] for row in parents}) != len(parents):
        raise ValueError("Repeated N1 parent seeds across files.")
    if refinement_prefix:
        original_by_seed = {row["parent_seed"]: row for row in parents}
        for replay in load_csv(refinement_prefix, "parents"):
            original = original_by_seed[replay["parent_seed"]]
            for key, value in original.items():
                if key != "cpu_seconds" and value != replay[key]:
                    raise ValueError(f"N1 replay changed {key} for seed {replay['parent_seed']}.")
        arms.extend(load_csv(refinement_prefix, "arms"))
    if len({row["arm_seed"] for row in arms}) != len(arms):
        raise ValueError("Repeated N1 arm seeds across files.")
    times = sorted({int(row["t0"]) for row in parents})
    groups = {}
    for time in times:
        cohort = [p for p in parents if int(p["t0"]) == time]
        kept = [p for p in cohort if int(p["kept"])]
        branch = [row for row in arms if int(row["t0"]) == time]
        lengths = sorted({float(row["ell"]) for row in branch})
        n = len(kept)
        assert len(branch) == len(lengths) * n
        branch.sort(key=lambda row: (int(row["rep"]), float(row["ell"])))
        n_draws = rng.integers(0, n, size=(REPEATS, n))
        paired = np.array([[int(row[key]) for key in ENDPOINTS] for row in branch])
        paired = paired.reshape(n, len(lengths), len(ENDPOINTS))
        groups[time] = (lengths, paired, n_draws, proportion(len(cohort) - n, len(cohort)))
    output = {"groups": {}, "endpoints": {}}
    for time, (lengths, paired, _, dropped) in groups.items():
        output["groups"][time] = {"lengths": lengths, "kept": len(paired), "dropout": dropped,
                                  "largest_length_ratio": max(np.divide(lengths[1:], lengths[:-1]))}
    for endpoint_index, name in enumerate(ENDPOINTS):
        cells = {}
        points = []
        draw_sets = []
        for time, (lengths, paired, draws, _) in groups.items():
            lengths = np.asarray(lengths)
            data = paired[:, :, endpoint_index]
            n = len(data)
            counts = data.sum(axis=0)
            x = np.log(lengths)
            log_midpoint, logit_slope = logistic(x, counts, n)
            boot = np.array([logistic(x, hits, n) for hits in data[draws].sum(axis=1)])
            curves = [dict(ell=float(ell), **proportion(hits, n))
                      for ell, hits in zip(lengths, counts)]
            below = lengths[counts / n < 0.5]
            above = lengths[counts / n >= 0.5]
            difference = data != paired[:, :, endpoint_index ^ 1]
            cells[time] = {
                "ell50": stat(np.exp(log_midpoint), np.exp(boot[:, 0])),
                "log_width_10_90": stat(2 * math.log(9) / logit_slope,
                                        2 * math.log(9) / boot[:, 1]),
                "half_threshold_grid_bracket": [
                    float(below[-1]) if len(below) else None,
                    float(above[0]) if len(above) else None,
                ],
                "mixed_grid_points": int(np.count_nonzero((counts > 0) & (counts < n))),
                "points_10_90": int(np.count_nonzero((counts >= 0.1 * n) & (counts <= 0.9 * n))),
                "other_time_disagreements_by_length": [
                    proportion(int(value), n) for value in difference.sum(axis=0)
                ],
                "curve": curves,
            }
            points.append(log_midpoint)
            draw_sets.append(boot[:, 0])
        boot = np.column_stack(draw_sets)
        points = np.asarray(points)
        output["endpoints"][name] = {
            "cells": cells, "slopes": slopes(np.array(times), points, boot),
            "fixed_exponents": fixed_exponents(np.array(times), points, boot),
        }
    return output


def growth(lag, paths, start):
    """Fit the initial small-deviation segment with and without pointwise trimming."""
    inside = abs(paths) < 0.3
    fraction_inside = inside.mean(axis=0)
    outside = np.flatnonzero(fraction_inside < 0.90)
    stop = outside[0] if outside.size else len(lag)
    selected = (lag >= start) & (np.arange(len(lag)) < stop)
    positions = np.flatnonzero(selected)
    if len(positions) < 3:
        return np.nan, np.nan, positions
    observations = paths[:, selected]
    keep = inside[:, selected]
    full_variance = observations.var(axis=0, ddof=1)
    counts = keep.sum(axis=0)
    means = (observations * keep).sum(axis=0) / counts
    variance = (((observations - means)**2) * keep).sum(axis=0) / (counts - 1)
    if np.any(variance <= 0) or np.any(full_variance <= 0):
        return np.nan, np.nan, positions
    return (
        float(np.polyfit(lag[selected], np.log(variance), 1)[0] / 2),
        float(np.polyfit(lag[selected], np.log(full_variance), 1)[0] / 2),
        positions,
    )


def first_passage_median(times, censored):
    """Kaplan–Meier median for a common administrative censoring time."""
    n = len(times)
    exits = times[~censored]
    k = (n - 1) // 2
    return float(np.partition(exits, k)[k]) if n and len(exits) > k else np.nan


def log_slopes(times, values, resamples, sign=1):
    if len(values) < 2:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        point = sign * np.log(values)
        boots = sign * np.log(np.column_stack(resamples))
    return slopes(np.asarray(times), point, boots)


def paired_escape_slope_differences(escape_slopes):
    baseline_times, baseline_values, baseline_boot = escape_slopes[0.6]
    differences = {}
    for radius in (0.8, 1.0):
        times, values, boot = escape_slopes[radius]
        if times != baseline_times or len(times) < 2:
            continue
        point = np.log(values) - np.log(baseline_values)
        with np.errstate(divide="ignore", invalid="ignore"):
            resamples = np.log(np.column_stack(boot)) - np.log(np.column_stack(baseline_boot))
        differences[str(radius)] = slopes(np.asarray(times), point, resamples)["overall"]
    return differences


def pointwise_sd(lags, paths, draws):
    """Summarize ensemble spread at each recorded lag with paired resamples."""
    n = len(paths)
    counts = np.zeros((len(draws), n))
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    centred = paths - paths.mean(axis=0)
    bootstrap_mean = counts @ centred / n
    bootstrap_ss = counts @ (centred**2) - n * bootstrap_mean**2
    bootstrap_sd = np.sqrt(np.maximum(0.0, bootstrap_ss) / (n - 1))
    return {
        "lag": lags.tolist(),
        "n": n,
        "sd": paths.std(axis=0, ddof=1).tolist(),
        "ci95": np.quantile(bootstrap_sd, [0.025, 0.975], axis=0).T.tolist(),
    }


def summarize_n2(prefixes, rng, dense_prefix=None):
    predictions = json.loads((HERE / "n2_prediction.json").read_text())
    rows = [row for prefix in prefixes for row in load_csv(prefix, "raw")]
    dense_rows = {}
    if dense_prefix:
        dense_rows = {r["parent_seed"]: r for r in load_csv(dense_prefix, "raw")}
        dense_predictions = json.loads((HERE / "n2_dense_prediction.json").read_text())["cells"]
    if len({r["parent_seed"] for r in rows}) != len(rows):
        raise ValueError("Repeated N2 parent seeds across files.")
    output = {}
    for model, cells in predictions["cells"].items():
        output[model] = {"cells": {}, "slopes": {}}
        growth_t, measured, growth_boot = [], [], []
        escape_slopes = {r: ([], [], []) for r in RADII}
        for hold, prediction in cells.items():
            group = [r for r in rows if r["model"] == model and int(r["hold"]) == int(hold)]
            n = len(group)
            if not n:
                continue
            observations = group
            if dense_prefix and hold in dense_predictions[model]:
                observations = [dense_rows[r["parent_seed"]] for r in group]
                for original, replay in zip(group, observations):
                    for column in ("release_seed", "horizon", "raw_at_release", "frozen_points",
                                   "proposals", "accepted", "smooth_0"):
                        if original[column] != replay[column]:
                            raise ValueError(f"N2 replay changed {column} for seed {original['parent_seed']}.")
                prediction = dense_predictions[model][hold]
            lags = np.array(prediction["lag"])
            paths = np.array([[float(r[f"smooth_{i}"]) - float(r["ju"])
                               for i in range(len(lags))] for r in observations])
            raw = np.array([float(r["raw_at_release"]) for r in group])
            draws = rng.integers(0, n, size=(REPEATS, n))
            lambda_pred = prediction["lambda_pred"]
            delay = predictions["delay"]
            rate, untrimmed, positions = growth(lags, paths, delay)
            rates = np.array([growth(lags, paths[draw], delay)[:2] for draw in draws])
            later_start = delay + 0.25 / lambda_pred
            late_rate, _, late_positions = growth(lags, paths, later_start)
            late_rates = np.array([growth(lags, paths[draw], later_start)[0] for draw in draws])
            variance_model = np.asarray(prediction["linear_variance"])
            model_rate = (float(np.polyfit(lags[positions], np.log(variance_model[positions]), 1)[0] / 2)
                          if len(positions) >= 3 else None)
            if rate > 0:
                growth_t.append(int(hold))
                measured.append(rate)
                growth_boot.append(rates[:, 0])
            raw_sd = stat(raw.std(ddof=1), raw[draws].std(axis=1, ddof=1))
            sd_curve = pointwise_sd(lags, paths, draws)
            valid_window = {
                "first_lag": float(lags[positions[0]]),
                "last_lag": float(lags[positions[-1]]),
                "n_times": len(positions),
                "min_inside": int(np.min(np.sum(abs(paths[:, positions]) < 0.30, axis=0))),
            } if len(positions) else None
            entry = {
                "n": n, "lambda_pred": lambda_pred, "lambda_modes": prediction["lambda_modes"],
                "lambda_meas": stat(rate, rates[:, 0]),
                "lambda_ratio": stat(rate / lambda_pred, rates[:, 0] / lambda_pred),
                "untrimmed_lambda_ratio": stat(untrimmed / lambda_pred, rates[:, 1] / lambda_pred),
                "deterministic_same_window_ratio": model_rate / lambda_pred if model_rate else None,
                "late_start_lambda_ratio": stat(late_rate / lambda_pred, late_rates / lambda_pred),
                "late_start_fit_points": len(late_positions),
                "fit_window": valid_window, "raw_sd_at_release": raw_sd,
                "smooth_sd_at_release": {
                    "value": sd_curve["sd"][0], "ci95": sd_curve["ci95"][0],
                    "bootstrap_valid": len(draws),
                },
                "smooth_sd_by_lag": sd_curve,
                "horizon": float(lags[-1]), "escape": {},
            }
            for radius, (times, medians, boots) in escape_slopes.items():
                entry_values = np.array([float(r[f"time_{radius}"]) for r in group])
                is_censored = np.array([bool(int(r[f"censored_{radius}"])) for r in group])
                side = np.array([int(r[f"first_side_{radius}"]) for r in group])
                starts_inside = abs(paths[:, 0]) <= radius
                entry_samples = entry_values[starts_inside]
                censor_samples = is_censored[starts_inside]
                median = first_passage_median(entry_samples, censor_samples)
                n_inside = len(entry_samples)
                paired_draws = [draw[starts_inside[draw]] for draw in draws]
                median_bootstrap = np.array([
                    first_passage_median(entry_values[draw], is_censored[draw])
                    for draw in paired_draws
                ])
                if median > 0:
                    times.append(int(hold))
                    medians.append(median)
                    boots.append(median_bootstrap)
                observed = starts_inside & ~is_censored
                entry["escape"][str(radius)] = {
                    "median": stat(median, median_bootstrap),
                    "outside_at_release": proportion(n - n_inside, n),
                    "censored": proportion(np.sum(censor_samples), n_inside),
                    "low_first_exit": proportion(np.sum(observed & (side < 0)), np.sum(observed)),
                    "high_first_exit": proportion(np.sum(observed & (side > 0)), np.sum(observed)),
                    "high_at_horizon": proportion(sum(int(r["terminal_in_high"]) for r in group), n),
                    "low_at_horizon": proportion(sum(int(r["terminal_in_low"]) for r in group), n),
                }
            output[model]["cells"][hold] = entry
        output[model]["slopes"] = {
            "prediction_exponent": next(iter(cells.values()))["exponent"],
            "growth_times": growth_t,
            "negative_growth_slope": log_slopes(growth_t, measured, growth_boot, -1),
            "negative_growth_slope_last_three": log_slopes(
                growth_t[-3:], measured[-3:], growth_boot[-3:], -1,
            ),
            "escape": {
                str(r): {"times": times, "slopes": log_slopes(times, medians, boot)}
                for r, (times, medians, boot) in escape_slopes.items()
            },
            "escape_slope_differences_from_0.6": paired_escape_slope_differences(escape_slopes),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n1", nargs="*")
    parser.add_argument("--n1-refine")
    parser.add_argument("--n2", nargs="*")
    parser.add_argument("--n2-dense")
    parser.add_argument("--output", type=Path, default=HERE / "summary.json")
    args = parser.parse_args()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    result = {"bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_repeats": REPEATS}
    if args.n1:
        result["N1"] = summarize_n1(args.n1, rng, args.n1_refine)
    if args.n2:
        result["N2"] = summarize_n2(args.n2, rng, args.n2_dense)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
