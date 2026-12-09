#!/usr/bin/env python3
"""Bootstrap summaries for the small-grid N1 and N2 runs."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
SEED = 2026120803
YC = 0.7434426167709481


def read_csv(name):
    with (HERE / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def wilson(successes, total, z=1.959963984540054):
    if total == 0:
        return [None, None]
    p = successes / total
    den = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def logistic_fit(rows, endpoint, exponent=None):
    observed = [row for row in rows if row[endpoint] in ("0", "1")]
    if not observed:
        return None
    outcome = np.array([float(row[endpoint]) for row in observed])
    log_x = np.log(np.array([float(row["x"]) for row in observed]))
    log_t = np.log(np.array([float(row["T0"]) for row in observed]))
    if exponent is None:
        design = np.column_stack((np.ones(len(observed)), log_x, log_t))

        def objective(beta):
            eta = design @ beta
            return float(np.sum(np.logaddexp(0.0, eta) - outcome * eta))

        fit = minimize(objective, np.array([-1.0, 2.0, 0.0]), method="BFGS")
        intercept, slope_x, slope_t = fit.x
        if abs(slope_x) < 1.0e-8:
            return {"ok": False, "message": "logistic x slope is near zero"}
        return {
            "ok": bool(fit.success),
            "exponent": float(YC - slope_t / slope_x),
            "slope_x": float(slope_x),
            "log_likelihood": float(-objective(fit.x)),
            "n": len(observed),
        }

    log_length = log_x + (YC - exponent) * log_t
    design = np.column_stack((np.ones(len(observed)), log_length))

    def objective(beta):
        eta = design @ beta
        return float(np.sum(np.logaddexp(0.0, eta) - outcome * eta))

    fit = minimize(objective, np.array([-1.0, 2.0]), method="BFGS")
    return {
        "ok": bool(fit.success),
        "log_likelihood": float(-objective(fit.x)),
        "n": len(observed),
    }


def n1_crossing(rows, endpoint, t0):
    group = [row for row in rows if float(row["T0"]) == t0 and row["prehistory_dropped"] == "0"]
    if not group:
        return None
    by_x = defaultdict(list)
    for row in group:
        by_x[float(row["x"])].append(int(row[endpoint]))
    points = []
    for x, values in sorted(by_x.items()):
        p = sum(values) / len(values)
        ell = x * t0**YC
        points.append((ell, p))
    for (ell0, p0), (ell1, p1) in zip(points, points[1:]):
        if p0 < 0.5 <= p1 and p1 != p0:
            fraction = (0.5 - p0) / (p1 - p0)
            return math.exp(math.log(ell0) + fraction * math.log(ell1 / ell0))
    return None


def n1_bootstrap(rows, endpoint, t0s, bootstrap_count=1000):
    rng = np.random.default_rng(SEED)
    by_t0 = {}
    for t0 in t0s:
        accepted = [r for r in rows if float(r["T0"]) == t0 and r["prehistory_dropped"] == "0"]
        parents = sorted({r["parent_seed"] for r in accepted})
        parent_rows = {parent: [r for r in accepted if r["parent_seed"] == parent] for parent in parents}
        samples = []
        for _ in range(bootstrap_count):
            if not parents:
                break
            chosen = rng.choice(parents, size=len(parents), replace=True)
            replicate_rows = []
            for parent in chosen:
                replicate_rows.extend(parent_rows[parent])
            estimate = n1_crossing(replicate_rows, endpoint, t0)
            if estimate is not None:
                samples.append(estimate)
        by_t0[t0] = {
            "ell50": n1_crossing(rows, endpoint, t0),
            "bootstrap_ci95": (
                [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
                if samples else None
            ),
            "retained_parent_paths": len(parents),
        }
    if len(t0s) != 2 or any(by_t0[t]["ell50"] is None for t in t0s):
        return by_t0, None
    point_slope = math.log(by_t0[t0s[1]]["ell50"] / by_t0[t0s[0]]["ell50"]) / math.log(t0s[1] / t0s[0])
    slopes = []
    for _ in range(bootstrap_count):
        values = []
        for t0 in t0s:
            accepted = [r for r in rows if float(r["T0"]) == t0 and r["prehistory_dropped"] == "0"]
            parents = sorted({r["parent_seed"] for r in accepted})
            if not parents:
                values = []
                break
            parent_rows = {parent: [r for r in accepted if r["parent_seed"] == parent] for parent in parents}
            chosen = rng.choice(parents, size=len(parents), replace=True)
            replicate_rows = []
            for parent in chosen:
                replicate_rows.extend(parent_rows[parent])
            crossing = n1_crossing(replicate_rows, endpoint, t0)
            if crossing is None:
                values = []
                break
            values.append(crossing)
        if len(values) == 2:
            slopes.append(math.log(values[1] / values[0]) / math.log(t0s[1] / t0s[0]))
    by_t0["slope"] = point_slope
    by_t0["slope_ci95"] = (
        [float(np.quantile(slopes, 0.025)), float(np.quantile(slopes, 0.975))]
        if slopes else None
    )
    return by_t0, point_slope


def summarize_n1():
    rows = read_csv("n1_raw.csv")
    t0s = sorted({float(r["T0"]) for r in rows})
    summary = {
        "status": "数值。KMC thinning + 32-mode kernel; seeds in n1_raw.csv.",
        "tube_radius": float(rows[0]["tube_radius"]),
        "dropout_by_T0": {},
        "curves": [],
    }
    for t0 in t0s:
        parents = [r for r in rows if float(r["T0"]) == t0 and float(r["x"]) == min(float(x["x"]) for x in rows if float(x["T0"]) == t0)]
        dropped = sum(int(r["prehistory_dropped"]) for r in parents)
        summary["dropout_by_T0"][str(int(t0))] = {
            "dropped": dropped,
            "total": len(parents),
            "rate": dropped / len(parents),
            "wilson95": wilson(dropped, len(parents)),
        }
        for endpoint in ("success_release", "success_10ell", "success_100ell"):
            by_x = defaultdict(list)
            for row in rows:
                if float(row["T0"]) == t0 and row["prehistory_dropped"] == "0":
                    by_x[float(row["x"])].append(int(row[endpoint]))
            for x, values in sorted(by_x.items()):
                successes = sum(values)
                summary["curves"].append({
                    "T0": int(t0),
                    "x": x,
                    "ell": x * t0**YC,
                    "endpoint": endpoint,
                    "successes": successes,
                    "retained_n": len(values),
                    "probability": successes / len(values),
                    "wilson95": wilson(successes, len(values)),
                })

    summary["ell50_and_slope"] = {}
    for endpoint in ("success_10ell", "success_100ell"):
        estimates, slope = n1_bootstrap(rows, endpoint, t0s)
        summary["ell50_and_slope"][endpoint] = {
            "by_T0": {str(int(t)): estimates[t] for t in t0s},
            "slope": slope,
            "slope_ci95": estimates.get("slope_ci95"),
        }

    for endpoint in ("success_10ell", "success_100ell"):
        fit = logistic_fit(rows, endpoint)
        if fit and fit.get("ok"):
            bootstrap = []
            rng = np.random.default_rng(SEED + (0 if endpoint == "success_10ell" else 1))
            t0_groups = {}
            for t0 in t0s:
                accepted = [r for r in rows if float(r["T0"]) == t0 and r["prehistory_dropped"] == "0"]
                parents = sorted({r["parent_seed"] for r in accepted})
                t0_groups[t0] = (parents, {p: [r for r in accepted if r["parent_seed"] == p] for p in parents})
            for _ in range(500):
                resampled = []
                for t0 in t0s:
                    parents, grouped = t0_groups[t0]
                    if not parents:
                        continue
                    for parent in rng.choice(parents, size=len(parents), replace=True):
                        resampled.extend(grouped[parent])
                bootfit = logistic_fit(resampled, endpoint)
                if bootfit and bootfit.get("ok"):
                    bootstrap.append(bootfit["exponent"])
            fit["bootstrap_ci95"] = (
                [float(np.quantile(bootstrap, .025)), float(np.quantile(bootstrap, .975))]
                if bootstrap else None
            )
            fit["fixed_exponent_loglik"] = {
                str(y): logistic_fit(rows, endpoint, exponent=y)["log_likelihood"]
                for y in (.65, YC, .85)
            }
        summary.setdefault("logistic_exponent", {})[endpoint] = fit

    with (HERE / "n1_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def km_median(times, censored):
    data = sorted(zip(times, censored), key=lambda x: x[0])
    at_risk = len(data)
    survival = 1.0
    index = 0
    while index < len(data):
        time = data[index][0]
        deaths = 0
        removed = 0
        while index < len(data) and data[index][0] == time:
            deaths += 1 - data[index][1]
            removed += 1
            index += 1
        if at_risk:
            survival *= 1.0 - deaths / at_risk
        if survival <= .5:
            return time
        at_risk -= removed
    return None


def summarize_n2():
    rows = read_csv("n2_raw.csv")
    models = sorted({r["model"] for r in rows})
    holds = sorted({float(r["hold_time"]) for r in rows})
    radii = sorted({float(r["radius"]) for r in rows})
    rng = np.random.default_rng(SEED + 100)
    summary = {
        "status": "数值。KMC thinning + 32-mode kernel; seeds in n2_raw.csv.",
        "escape_summaries": [],
    }
    for model in models:
        for radius in radii:
            medians = {}
            for hold in holds:
                group = [r for r in rows if r["model"] == model
                         and float(r["radius"]) == radius
                         and float(r["hold_time"]) == hold]
                outside = [
                    row for row in group
                    if abs(float(row["phi_at_release"]) - float(row["ju"])) > radius
                ]
                group_inside = [row for row in group if row not in outside]
                times = [float(r["escape_time"]) for r in group_inside]
                censored = [int(r["censored"]) for r in group_inside]
                median = km_median(times, censored)
                boots = []
                for _ in range(1000):
                    if not group_inside:
                        break
                    ids = rng.integers(0, len(group_inside), size=len(group_inside))
                    bmedian = km_median([times[i] for i in ids], [censored[i] for i in ids])
                    if bmedian is not None:
                        boots.append(bmedian)
                median_ci = (
                    [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]
                    if boots else None
                )
                sides = [
                    int(r["escape_side"]) for r in group_inside
                    if not int(r["censored"])
                ]
                summary["escape_summaries"].append({
                    "model": model,
                    "radius": radius,
                    "hold_time": int(hold),
                    "n": len(group),
                    "started_inside_radius": len(group_inside),
                    "outside_at_release": len(outside),
                    "outside_at_release_wilson95": wilson(len(outside), len(group)),
                    "median": median,
                    "bootstrap_ci95": median_ci,
                    "censored": sum(censored),
                    "exit_low": sum(x < 0 for x in sides),
                    "exit_high": sum(x > 0 for x in sides),
                    "exit_direction_wilson95_low": wilson(sum(x < 0 for x in sides), len(sides)),
                })
                medians[hold] = (median, boots)
            valid_holds = [h for h in holds if medians[h][0] is not None]
            if len(valid_holds) >= 2:
                log_holds = np.log(np.asarray(valid_holds, dtype=float))
                point_medians = np.log(np.asarray([medians[h][0] for h in valid_holds]))
                slope = float(np.polyfit(log_holds, point_medians, 1)[0])
                slope_boot = []
                for _ in range(1000):
                    sampled_logs = []
                    if any(not medians[h][1] for h in valid_holds):
                        break
                    for h in valid_holds:
                        median_sample = rng.choice(medians[h][1])
                        sampled_logs.append(math.log(median_sample))
                    slope_boot.append(float(np.polyfit(log_holds, sampled_logs, 1)[0]))
                summary.setdefault("scaling_slopes", []).append({
                    "model": model,
                    "radius": radius,
                    "slope": slope,
                    "hold_times_used": valid_holds,
                    "predicted_1_over_local_slope": None,
                    "bootstrap_ci95": (
                        [float(np.quantile(slope_boot, .025)), float(np.quantile(slope_boot, .975))]
                        if slope_boot else None
                    ),
                })
    for entry in summary.get("scaling_slopes", []):
        matching = next(s for s in summary["escape_summaries"]
                        if s["model"] == entry["model"] and s["radius"] == entry["radius"])
        source_model = next(r for r in rows if r["model"] == entry["model"])
        local_slope = float(source_model["slope_at_ju"])
        entry["local_slope"] = local_slope
        entry["predicted_1_over_local_slope"] = 1.0 / local_slope

    with (HERE / "n2_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main():
    n1 = summarize_n1()
    n2 = summarize_n2()
    print(json.dumps({
        "N1_retention": n1["dropout_by_T0"],
        "N1_ell50_and_slope": n1["ell50_and_slope"],
        "N1_logistic_exponent": n1.get("logistic_exponent"),
        "N2_scaling_slopes": n2.get("scaling_slopes"),
        "outputs": ["n1_summary.json", "n2_summary.json"],
    }, indent=2))


if __name__ == "__main__":
    main()
