#!/usr/bin/env python3
"""Parent-level inference for the extended N1 and N3, and read-only N2 reanalysis."""

import argparse
import csv
import json
import math
from collections import defaultdict

import numpy as np

from fit_curves import ENDPOINTS, RADII, first_passage_median, growth, logistic, proportion, slopes, stat
from nucleation import HERE, YC, cell_key, kernel_weight, load_json, load_rows


PREVIOUS = HERE.parent / "initial"
H2_SEED = 24212024
N2_SEED = 24222024
N3_SEED = 24232024
BOOTSTRAPS = 1000


def csv_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def previous_n1():
    cohorts = {}
    for group in ("formal_lower", "formal_top_first", "formal_top_second", "formal_refinement"):
        if group != "formal_refinement":
            for row in csv_rows(PREVIOUS / f"{group}_parents.csv"):
                seed = int(row["parent_seed"])
                cohorts[seed] = {"parent": {"t0": int(row["t0"]), "parent_seed": seed,
                                            "kept": bool(int(row["kept"]))}, "arms": []}
        for row in csv_rows(PREVIOUS / f"{group}_arms.csv"):
            arm = {endpoint: int(row[endpoint]) for endpoint in ENDPOINTS}
            cohorts[int(row["parent_seed"])]["arms"].append(dict(arm, ell=float(row["ell"])))
    return list(cohorts.values())


def round4_paths(prefix):
    return [path for batch in load_rows(HERE / f"{prefix}_paths.jsonl") for path in batch["paths"]]


def success_curves(rows, rng, primary):
    retained = [row for row in rows if row["parent"]["kept"]]
    n = len(retained)
    controls = [row["parent"]["baseline"]["crossed"] for row in retained
                if "baseline" in row["parent"]]
    summary = dict(n=n, attempted=len(rows), dropped=proportion(len(rows) - n, len(rows)),
                   zero_pulse_crossings=proportion(sum(controls), len(controls)))
    if not n:
        return summary, np.full(2, np.nan), np.full((BOOTSTRAPS, 2), np.nan)
    lengths = np.array(sorted(arm["ell"] for arm in retained[0]["arms"]))
    paired = []
    for row in retained:
        arms = sorted(row["arms"], key=lambda arm: arm["ell"])
        if not np.array_equal(lengths, [arm["ell"] for arm in arms]):
            raise ValueError(f"Incomplete set of lengths for seed {row['parent']['parent_seed']}.")
        paired.append([[arm[name] for name in ENDPOINTS] for arm in arms])
    paired = np.array(paired)
    names = [primary, *(name for name in ENDPOINTS if name != primary)]
    summary["lengths"] = lengths.tolist()
    disagreement = np.any(paired != paired[:, :, :1], axis=2)
    summary["endpoint_disagreement"] = {
        "count": int(disagreement.sum()), "n": n * len(lengths),
        "parents_with_disagreement": proportion(np.count_nonzero(disagreement.any(axis=1)), n),
    }
    summary["endpoints"] = {}
    draws = rng.integers(0, n, size=(BOOTSTRAPS, n))
    for name in names:
        y = paired[:, :, ENDPOINTS.index(name)]
        if name != primary and np.array_equal(y, paired[:, :, ENDPOINTS.index(primary)]):
            summary["endpoints"][name] = {"same_outcomes_as": primary}
            continue
        counts = y.sum(axis=0)
        half, width = fit_logistic(lengths, counts, n)
        boot = np.array([fit_logistic(lengths, b, n) for b in y[draws].sum(axis=1)])
        summary["endpoints"][name] = {
            "ell50": stat(np.exp(half), np.exp(boot[:, 0])),
            "W": stat(width, boot[:, 1]),
            "curve": [dict(ell=float(l), **proportion(k, n)) for l, k in zip(lengths, counts)],
            "p10_p90_n": int(np.count_nonzero((counts >= 0.1 * n) & (counts <= 0.9 * n))),
            "grid_bracket": next(([float(a), float(b)] for a, b, p, q in
                                  zip(lengths[:-1], lengths[1:], counts[:-1], counts[1:])
                                  if p < 0.5 * n <= q), None),
        }
        if name == primary:
            point = np.array([half, width])
            samples = boot
    return summary, point, samples


def fit_logistic(lengths, counts, n):
    half, slope = logistic(np.log(lengths), counts, n)
    if not math.isfinite(half) or not lengths[0] <= math.exp(half) <= lengths[-1]:
        return math.nan, math.nan
    return half, 2 * math.log(9) / slope


def natural_variables(t0, log_ell):
    length = np.exp(log_ell)
    z = np.log1p(t0 + length)
    new_mass = np.log1p(length)
    return z, new_mass / z, new_mass - YC * z


def weighted_line(x, y, weights):
    weights = weights / weights.sum()
    mean_x = np.sum(x * weights, axis=-1, keepdims=True)
    mean_y = np.sum(y * weights, axis=-1, keepdims=True)
    centered = x - mean_x
    b = np.sum(centered * (y - mean_y) * weights, axis=-1)
    b /= np.sum(centered**2 * weights, axis=-1)
    return mean_y[..., 0] - b * mean_x[..., 0], b


def in_logell(kind, times, intercept, slope, initial):
    if kind == "a":
        return intercept[..., None] + slope[..., None] * np.log(times)
    # Express every model's prediction as log ell at the observed t0 values.
    log_ell = np.broadcast_to(initial, intercept.shape + times.shape).copy()
    for _ in range(8):
        ell = np.exp(log_ell)
        z = np.log1p(times + ell)
        if kind == "b":
            target = intercept[..., None] + slope[..., None] * z
            derivative = slope[..., None]
        else:
            target = YC * z + intercept[..., None] + slope[..., None] * np.log(z)
            derivative = YC + slope[..., None] / z
        log_ell -= (np.log1p(ell) - target) / (ell / (1 + ell) - derivative * ell / (1 + times + ell))
    return log_ell


def threshold_fit(kind, times, point, boot):
    weights = 1.0 / boot.var(axis=0, ddof=1)

    def fit(log_ell, include):
        z, _, c = natural_variables(times, log_ell)
        if kind == "a":
            x, y = np.log(times), log_ell
        elif kind == "b":
            x, y = z, np.logaddexp(0, log_ell)
        else:
            x, y = np.log(z), c
        a, b = weighted_line(x[..., include], y[..., include], weights[include])
        fitted = in_logell(kind, times, a, b, point)
        return a, b, fitted

    include = np.ones(len(times), dtype=bool)
    a, b, fitted = fit(point, include)
    a_boot, b_boot, fitted_boot = fit(boot, include)
    null = fitted + boot - point
    _, _, null_fit = fit(null, include)
    ss = float(np.sum(weights * (fitted - point)**2))
    null_ss = np.sum(weights * (null_fit - null)**2, axis=-1)
    loo = []
    for index in range(len(times)):
        include[index] = False
        _, _, withheld = fit(point, include)
        _, _, withheld_boot = fit(boot, include)
        loo.append((withheld[index] - point[index], withheld_boot[:, index] - boot[:, index]))
        include[index] = True
    # Independent parent bootstrap within each t0. No population inference on the t0 grid.
    names = {"a": ("a", "y"), "b": ("a", "y_infinity"), "c": ("c0", "c1")}[kind]
    return {
        "parameters": {names[0]: stat(a, a_boot), names[1]: stat(b, b_boot)},
        "fitted_ell": np.exp(fitted).tolist(),
        "weighted_residual_ss": stat(ss, np.sum(weights * (fitted_boot - boot)**2, axis=-1)),
        "lack_of_fit_p": float((1 + np.sum(null_ss >= ss)) / (1 + len(null_ss))),
        "rmse_log_ell": stat(np.sqrt(np.mean((fitted - point)**2)),
                             np.sqrt(np.mean((fitted_boot - boot)**2, axis=-1))),
        "loo_rmse_log_ell": stat(np.sqrt(np.mean([p**2 for p, _ in loo])),
                                 np.sqrt(np.mean([d**2 for _, d in loo], axis=0))),
    }


def width_fit(log_x, log_x_boot, log_w, log_w_boot):
    log_x_boot = np.broadcast_to(log_x_boot, log_w_boot.shape)
    weights = 1 / log_w_boot.var(axis=0, ddof=1)
    a, b = weighted_line(log_x, log_w, weights)
    boot_a, boot_b = weighted_line(log_x_boot, log_w_boot, weights)
    fitted = a + b * log_x
    fitted_boot = boot_a[:, None] + boot_b[:, None] * log_x_boot
    null_w = fitted + log_w_boot - log_w
    null_a, null_b = weighted_line(log_x_boot, null_w, weights)
    null_fit = null_a[:, None] + null_b[:, None] * log_x_boot
    ss = float(np.sum(weights * (fitted - log_w)**2))
    null_ss = np.sum(weights * (null_fit - null_w)**2, axis=-1)
    loo = []
    for index in range(len(log_w)):
        keep = np.arange(len(log_w)) != index
        aa, bb = weighted_line(log_x[keep], log_w[keep], weights[keep])
        ba, bb_boot = weighted_line(log_x_boot[:, keep], log_w_boot[:, keep], weights[keep])
        loo.append((aa + bb * log_x[index] - log_w[index],
                    ba + bb_boot * log_x_boot[:, index] - log_w_boot[:, index]))
    return {
        "a": stat(a, boot_a), "slope": stat(b, boot_b), "fitted_W": np.exp(fitted).tolist(),
        "rmse_log_W": stat(np.sqrt(np.mean((fitted - log_w)**2)),
                           np.sqrt(np.mean((fitted_boot - log_w_boot)**2, axis=-1))),
        "loo_rmse_log_W": stat(np.sqrt(np.mean([p**2 for p, _ in loo])),
                               np.sqrt(np.mean([d**2 for _, d in loo], axis=0))),
        "weighted_residual_ss": stat(ss, np.sum(weights * (fitted_boot - log_w_boot)**2, axis=-1)),
        "lack_of_fit_p": float((1 + np.sum(null_ss >= ss)) / (1 + len(null_ss))),
    }


def n1(extension):
    rows = previous_n1()
    if extension:
        rows.extend(round4_paths(extension))
    groups = defaultdict(list)
    for row in rows:
        groups[row["parent"]["t0"]].append(row)
    times = np.array(sorted(groups), dtype=int)
    rng = np.random.default_rng(H2_SEED)
    cells = {}
    point_rows, bootstrap_rows = [], []
    for time in times:
        cell, point, bootstrap = success_curves(groups[time], rng, "mc10")
        cells[str(time)] = cell
        point_rows.append(point)
        bootstrap_rows.append(bootstrap)
    point = np.array(point_rows)
    boot = np.stack(bootstrap_rows, axis=1)
    good = np.isfinite(point).all(axis=1)
    t = times[good]
    point, boot = point[good], boot[:, good]
    boot = boot[np.isfinite(boot).all(axis=(1, 2))]
    z, w, c = natural_variables(t, point[:, 0])
    z_boot, w_boot, c_boot = natural_variables(t, boot[:, :, 0])
    for index, time in enumerate(t):
        cells[str(time)]["transform"] = {
            "Z": stat(z[index], z_boot[:, index]), "w50": stat(w[index], w_boot[:, index]),
            "w50_minus_yc": stat(w[index] - YC, w_boot[:, index] - YC),
            "c": stat(c[index], c_boot[:, index]),
        }
    drift = np.diff(c) / np.diff(np.log(t))
    drift_boot = np.diff(c_boot, axis=1) / np.diff(np.log(t))
    last_three = t[-3:].tolist()
    extrapolate, _ = weighted_line((1 / z)[-3:], w[-3:], np.ones(3))
    extrapolate_boot, _ = weighted_line((1 / z_boot)[:, -3:], w_boot[:, -3:], np.ones(3))
    width_drop = math.log(point[0, 1] / point[-1, 1])
    width_drop_boot = np.log(boot[:, 0, 1] / boot[:, -1, 1])
    no_drops = np.array([cells[str(time)]["dropped"]["count"] == 0 for time in t])
    sensitivity = {}
    if no_drops.sum() >= 3:
        sensitivity = {
            "t0": t[no_drops].tolist(),
            "threshold_fits": {
                name: threshold_fit(name, t[no_drops], point[no_drops, 0], boot[:, no_drops, 0])
                for name in ("a", "b", "c")
            },
        }
    return {
        "t0": t.tolist(), "cells": cells, "yc": YC, "seed": H2_SEED,
        "bootstrap_replicates": BOOTSTRAPS, "bootstrap_joint_valid": len(boot),
        "unweighted_last_three_w_extrapolation": {"times": last_three, **stat(extrapolate, extrapolate_boot)},
        "log_width_endpoint_drop": stat(width_drop, width_drop_boot),
        "log_width_endpoint_exponent": stat(-width_drop / math.log(t[-1] / t[0]),
                                            -width_drop_boot / math.log(t[-1] / t[0])),
        "ell_log_slopes": slopes(t, point[:, 0], boot[:, :, 0]),
        "c_log_drift": [
            dict(t0=[int(a), int(b)], **stat(drift[i], drift_boot[:, i]))
            for i, (a, b) in enumerate(zip(t[:-1], t[1:]))
        ],
        "c_drift_change": [
            dict(t0=[int(t[i]), int(t[i + 2])], **stat(drift[i + 1] - drift[i], drift_boot[:, i + 1] - drift_boot[:, i]))
            for i in range(len(drift) - 1)
        ],
        "threshold_fits": {name: threshold_fit(name, t, point[:, 0], boot[:, :, 0])
                           for name in ("a", "b", "c")},
        "zero_dropout_sensitivity": sensitivity,
        "width_fits": {
            "against_t0": width_fit(np.log(t), np.log(t), np.log(point[:, 1]), np.log(boot[:, :, 1])),
            "against_Z": width_fit(np.log(z), np.log(z_boot), np.log(point[:, 1]), np.log(boot[:, :, 1])),
        },
    }


def same_window_variance_ratios(lags, paths, delay, predicted_variance):
    _, empirical, window = growth(lags, paths, delay)
    if not np.isfinite(empirical):
        return np.nan, np.nan, np.nan
    theory = np.polyfit(lags[window], np.log(predicted_variance[window]), 1)[0] / 2
    return empirical / theory, empirical, theory


def n2():
    pred = load_json(PREVIOUS / "n2_prediction.json")
    dense = load_json(PREVIOUS / "n2_dense_prediction.json")
    primary = defaultdict(list)
    for name in ("n2_formal_top_raw.csv", "n2_formal_lower_raw.csv"):
        for row in csv_rows(PREVIOUS / name):
            primary[row["model"], row["hold"]].append(row)
    dense_paths = {row["parent_seed"]: row for row in csv_rows(PREVIOUS / "n2_dense_formal_raw.csv")}
    rng = np.random.default_rng(N2_SEED)
    result = {}
    largest_hold = "10000000"
    largest_ratios = []
    largest_ratio_boot = []
    largest_scaled_time = []
    largest_scaled_time_boot = []
    for model, meta in pred["cells"].items():
        cells = {}
        refs, medians = defaultdict(list), defaultdict(list)
        refs_boot, medians_boot = defaultdict(list), defaultdict(list)
        lambdas = []
        times = list(map(int, meta))
        for hold, original_prediction in meta.items():
            prediction = dense["cells"][model].get(hold, original_prediction)
            rows = primary[model, hold]
            observations = [dense_paths[r["parent_seed"]] for r in rows] if hold == "10000" else rows
            lags = np.array(prediction["lag"])
            paths = np.array([[float(row[f"smooth_{i}"]) - float(row["ju"]) for i in range(len(lags))]
                              for row in observations])
            n = len(rows)
            draws = rng.integers(0, n, size=(BOOTSTRAPS, n))
            lam = prediction["lambda_pred"]
            sigma = paths[:, 0].std(ddof=1)
            sigma_boot = paths[draws, 0].std(axis=1, ddof=1)
            lambdas.append(lam)
            theory_var = np.array(prediction["linear_variance"])
            q, emp, det = same_window_variance_ratios(lags, paths, pred["delay"], theory_var)
            boot = np.array([same_window_variance_ratios(lags, paths[d], pred["delay"], theory_var)
                             for d in draws])
            cell = {
                "n": n, "lambda_pred": lam, "sigma0": stat(sigma, sigma_boot), "escape": {},
                "full_over_linear": stat(q, boot[:, 0]),
                "full_over_lambda_pred": stat(emp / lam, boot[:, 1] / lam),
                "linear_over_lambda_pred": stat(det / lam, boot[:, 2] / lam),
            }
            for radius in RADII:
                exit_time = np.array([float(row[f"time_{radius}"]) for row in rows])
                censored = np.array([bool(int(row[f"censored_{radius}"])) for row in rows])
                inside = abs(paths[:, 0]) <= radius
                relevant = [d[inside[d]] for d in draws]
                median = first_passage_median(exit_time[inside], censored[inside])
                median_boot = np.array([first_passage_median(exit_time[d], censored[d]) for d in relevant])
                reference = math.log(radius / sigma)
                reference_boot = np.log(radius / sigma_boot)
                refs[radius].append(reference)
                refs_boot[radius].append(reference_boot)
                medians[radius].append(median)
                medians_boot[radius].append(median_boot)
                cell["escape"][str(radius)] = {
                    "tau_times_lambda": stat(median * lam, median_boot * lam),
                    "log_r_over_sigma0": stat(reference, reference_boot),
                    "relative_to_log_r_over_sigma0": stat(median * lam / reference,
                                                         median_boot * lam / reference_boot),
                }
                if hold == largest_hold and radius == 0.6:
                    largest_scaled_time.append(median * lam)
                    largest_scaled_time_boot.append(median_boot * lam)
            if hold == largest_hold:
                largest_ratios.append(q)
                largest_ratio_boot.append(boot[:, 0])
            cells[hold] = cell
        predicted_slope = -float(np.polyfit(np.log(times), np.log(lambdas), 1)[0])
        scaling = {}
        for radius in RADII:
            ref, ref_boot = np.log(refs[radius]), np.log(np.column_stack(refs_boot[radius]))
            obs, obs_boot = np.log(medians[radius]), np.log(np.column_stack(medians_boot[radius]))
            scaling[str(radius)] = {
                "observed": slopes(times, obs, obs_boot)["overall"],
                "log_factor": slopes(times, ref, ref_boot)["overall"],
                "corrected_prediction": slopes(times, ref - np.log(lambdas),
                                                ref_boot - np.log(lambdas))["overall"],
                "observed_minus_corrected": slopes(times, obs - ref + np.log(lambdas),
                                                   obs_boot - ref_boot + np.log(lambdas))["overall"],
            }
        result[model] = {"cells": cells, "lambda_pred_exponent_on_grid": predicted_slope,
                         "scaling": scaling}
    ratio_boot = np.column_stack(largest_ratio_boot)
    time_boot = np.column_stack(largest_scaled_time_boot)
    comparisons = {
        "minimum_relative_gap_percent": stat(100 * (1 - max(largest_ratios)),
                                             100 * (1 - ratio_boot.max(axis=1))),
        "maximum_relative_gap_percent": stat(100 * (1 - min(largest_ratios)),
                                             100 * (1 - ratio_boot.min(axis=1))),
        "max_min_scaled_time_ratio": stat(max(largest_scaled_time) / min(largest_scaled_time),
                                          time_boot.max(axis=1) / time_boot.min(axis=1)),
    }
    return dict(models=result, seed=N2_SEED, bootstrap_replicates=BOOTSTRAPS,
                largest_hold_comparisons=comparisons)


def n3():
    groups = defaultdict(list)
    for row in round4_paths("n3_formal"):
        parent = row["parent"]
        groups[cell_key(parent["alpha"], parent["t0"])].append(row)
    if (HERE / "n3_refine_run.json").is_file():
        originals = {row["parent"]["parent_seed"]: row for group in groups.values() for row in group}
        for row in round4_paths("n3_refine"):
            replay = row["parent"]
            prior = originals[replay["parent_seed"]]
            if any(value != prior["parent"][key] for key, value in replay.items() if key != "cpu_seconds"):
                raise ValueError(f"N3 refinement changed parent {replay['parent_seed']}.")
            prior["arms"].extend(row["arms"])
    plan = load_json(HERE / "n3_two_sides_config.json")
    rng = np.random.default_rng(N3_SEED)
    result = {}
    bootstrap_log_ratio = {}
    bootstrap_weight_error = {}
    for cfg in plan["cells"]:
        alpha, time = cfg["alpha"], cfg["t0"]
        key = cell_key(alpha, time)
        cell, fit, bootstrap = success_curves(groups[key], rng, "mc100")
        ell, ell_boot = math.exp(fit[0]), np.exp(bootstrap[:, 0])
        good = np.isfinite(ell_boot)
        weights_boot = np.full(len(ell_boot), np.nan)
        weights_boot[good] = [kernel_weight(length, time, alpha) - YC for length in ell_boot[good]]
        epsilon = (1 - alpha) * math.log(time)
        y_star = math.log1p(YC * math.expm1(epsilon)) / epsilon if epsilon else YC
        cell.update({
            "alpha": alpha, "t0": time, "sigma_frozen": cfg["sigma"], "radius": cfg["radius"],
            "ell_star": cfg["ell_star"], "epsilon": epsilon, "y_star": y_star,
            "ell50_over_ell_star": stat(ell / cfg["ell_star"], ell_boot / cfg["ell_star"]),
            "w50_minus_yc": stat(kernel_weight(ell, time, alpha) - YC if np.isfinite(ell) else None,
                                 weights_boot),
            "log_ell50_over_log_t0": stat(fit[0] / math.log(time), bootstrap[:, 0] / math.log(time)),
            "observed_minus_crossover_y": stat(fit[0] / math.log(time) - y_star,
                                               bootstrap[:, 0] / math.log(time) - y_star),
            "plot_eligible": bool(np.isfinite(fit[0]) and cell["zero_pulse_crossings"]["count"] == 0),
        })
        bootstrap_log_ratio[key] = bootstrap[:, 0] - math.log(cfg["ell_star"])
        bootstrap_weight_error[key] = weights_boot
        result[key] = cell
    valid = []
    for key, cell in result.items():
        anchor = cell_key(1.0, cell["t0"])
        if cell["plot_eligible"]:
            valid.append(key)
        if cell["plot_eligible"] and anchor in result and result[anchor]["plot_eligible"]:
            point = cell["w50_minus_yc"]["value"] - result[anchor]["w50_minus_yc"]["value"]
            cell["weight_error_minus_alpha1"] = stat(
                point, bootstrap_weight_error[key] - bootstrap_weight_error[anchor],
            )
    mean_ratios = {}
    for alpha in sorted({result[key]["alpha"] for key in valid}):
        matches = [key for key in valid if result[key]["alpha"] == alpha]
        values = [math.log(result[key]["ell50_over_ell_star"]["value"]) for key in matches]
        samples = np.column_stack([bootstrap_log_ratio[key] for key in matches])
        mean_ratios[str(alpha)] = {
            "t0": [result[key]["t0"] for key in matches],
            **stat(np.exp(np.mean(values)), np.exp(np.mean(samples, axis=1))),
        }
    common = {}
    if len(valid) >= 2:
        values = np.array([math.log(result[key]["ell50_over_ell_star"]["value"]) for key in valid])
        samples = np.column_stack([bootstrap_log_ratio[key] for key in valid])
        samples = samples[np.isfinite(samples).all(axis=1)]
        if len(samples) >= 20 and np.all(samples.var(axis=0, ddof=1) > 0):
            weights = 1.0 / samples.var(axis=0, ddof=1)
            centre = np.average(values, weights=weights)
            ss = float(np.sum(weights * (values - centre)**2))
            errors = samples - values
            null_ss = np.sum(weights * (errors - np.average(errors, weights=weights, axis=1)[:, None])**2,
                             axis=1)
            common = {
                "n_cells": len(valid), "ratio": stat(np.exp(centre), np.exp(np.average(
                    samples, weights=weights, axis=1))),
                "weighted_residual_ss": ss,
                "lack_of_fit_p": float((1 + np.sum(null_ss >= ss)) / (1 + len(null_ss))),
            }
    return dict(seed=N3_SEED, bootstrap_replicates=BOOTSTRAPS, primary="mc100", cells=result,
                geometric_ratio_by_alpha=mean_ratios, common_ratio_fit=common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("n1", "n2", "n3"))
    parser.add_argument("--old-only", action="store_true")
    args = parser.parse_args()
    if args.experiment == "n1":
        extension = None if args.old_only else "formal_extension"
        path = HERE / ("n1_old_recomputed.json" if args.old_only else "baseline_analysis.json")
        write_summary(path, n1(extension))
    elif args.experiment == "n2":
        write_summary(HERE / "n2_reanalysis.json", n2())
    else:
        write_summary(HERE / "n3_summary.json", n3())


def write_summary(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
