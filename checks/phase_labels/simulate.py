#!/usr/bin/env python3
"""Exact event-history, small-sample reference for finite-window dwell times."""
import argparse
import csv
import math
import random
import time
from collections import deque


def roots(asymmetric):
    def f(x):
        return ((1.2 if asymmetric else 1.0) * math.exp(math.tanh(x))
                - math.exp(-math.tanh(x)))
    out = []
    last_x, last_y = -8.0, f(-8.0) + 8.0
    for i in range(1, 8001):
        x = -8 + 16 * i / 8000
        y = f(x) - x
        if y == 0.0:
            out.append(x)
        elif last_y * y < 0:
            lo, hi = last_x, x
            for _ in range(50):
                mid = (lo + hi) / 2
                if (f(lo) - lo) * (f(mid) - mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            out.append((lo + hi) / 2)
        last_x, last_y = x, y
    return out


def run_path(seed, model, kernel, M, horizon, alphas):
    rng = random.Random(seed)
    asymmetric = model == "asym"
    j1, ju, j2 = roots(asymmetric)
    core_radius = .25 * min(ju - j1, j2 - ju)
    centers = (j1, j2)
    B = (1.2 * math.e + math.exp(-1)) if asymmetric else (math.e + math.exp(-1))
    events = deque()
    sample_window = deque(maxlen=12)
    occupation_window = deque(maxlen=2 * M)
    previous_core = None
    label = None
    exposures = [0.0, 0.0]
    switches = [0, 0]
    hits = {("sim", alpha, d): None for alpha in alphas for d in (0, 1)}
    hits.update({("occupation", alpha, d): None for alpha in alphas for d in (0, 1)})
    t, next_grid = 0.0, .5
    total_end = 20000.0 + horizon
    # exact thinning and exact direct convolution, dropping s <= t-M
    while t < total_end:
        candidate = t + rng.expovariate(B)
        while next_grid <= min(candidate, total_end):
            t = next_grid
            while events and events[0][0] <= t - M:
                events.popleft()
            if kernel == "reciprocal":
                numerator = sum(z / (1 + t - s) for s, z in events if s > t - M)
                denominator = math.log1p(max(min(t, M), 1))
            else:
                numerator = sum(z for s, z in events if s > t - M)
                denominator = max(min(t, M), 1)
            phi = numerator / denominator
            raw_core = next((i for i, c in enumerate(centers)
                             if abs(phi - c) <= core_radius), None)
            if previous_core is not None:
                occupation_window.append(previous_core)
            previous_core = raw_core
            sample_window.append(phi)
            elapsed = t - 20000.0
            if t >= 20000.0 and len(sample_window) == 12:
                smooth = sum(sample_window) / 12
                new_label = next((i for i, c in enumerate(centers)
                                  if abs(smooth - c) <= core_radius), None)
                if new_label is not None:
                    if label is None:
                        label = new_label
                    elif new_label != label:
                        switches[label] += 1
                        label = new_label
                for alpha in alphas:
                    if len(occupation_window) == 2 * M:
                        occ_label = next((i for i in (0, 1)
                                          if sum(x == i for x in occupation_window)
                                          >= alpha * len(occupation_window)), None)
                    else:
                        occ_label = None
                    for direction in (0, 1):
                        target = 1 - direction
                        if hits[("sim", alpha, direction)] is None and label == target:
                            hits[("sim", alpha, direction)] = max(0.0, elapsed)
                        if hits[("occupation", alpha, direction)] is None and occ_label == target:
                            hits[("occupation", alpha, direction)] = max(0.0, elapsed)
                if label is not None and t < total_end:
                    exposures[label] += min(.5, total_end - t)
            next_grid += .5
        if candidate >= total_end:
            break
        t = candidate
        while events and events[0][0] <= t - M:
            events.popleft()
        if kernel == "reciprocal":
            numerator = sum(z / (1 + t - s) for s, z in events if s > t - M)
            denominator = math.log1p(max(min(t, M), 1))
        else:
            numerator = sum(z for s, z in events if s > t - M)
            denominator = max(min(t, M), 1)
        phi = numerator / denominator
        kp = (1.2 if asymmetric else 1.0) * math.exp(math.tanh(phi))
        km = math.exp(-math.tanh(phi))
        mark = rng.random() * B
        if mark < kp:
            events.append((t, 1))
        elif mark < kp + km:
            events.append((t, -1))
    # A label already at the target at the fixed readout origin gives tau=0.
    for alpha in alphas:
        for direction in (0, 1):
            if hits[("sim", alpha, direction)] is None:
                hits[("sim", alpha, direction)] = horizon
            if hits[("occupation", alpha, direction)] is None:
                hits[("occupation", alpha, direction)] = horizon
    return exposures, switches, hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=26022026)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--horizon", type=float, default=5000)
    ap.add_argument("--alphas", type=float, nargs="+", default=[.6, .8])
    ap.add_argument("--timeout-seconds", type=float, default=90)
    ap.add_argument("--out", default="data/stationary_comparison.csv")
    args = ap.parse_args()
    start = time.monotonic()
    cases = [("sym", "reciprocal", 10), ("sym", "reciprocal", 14),
             ("sym", "reciprocal", 20), ("asym", "reciprocal", 10),
             ("sym", "uniform", 8), ("sym", "uniform", 12)]
    rows = []
    hit_rows = []
    for model, kernel, M in cases:
        path_values = []
        for rep in range(args.reps):
            if time.monotonic() - start > args.timeout_seconds:
                raise TimeoutError("internal time budget reached")
            path_seed = args.seed + 100000 * len(rows) + rep
            result = run_path(path_seed, model, kernel, M, args.horizon, args.alphas)
            path_values.append(result)
            for alpha in args.alphas:
                for direction in (0, 1):
                    sim_time = result[2][("sim", alpha, direction)]
                    occupation_time = result[2][("occupation", alpha, direction)]
                    hit_rows.append(dict(seed=path_seed, model=model, kernel=kernel,
                                         M=M, alpha=alpha,
                                         direction="1to2" if direction == 0 else "2to1",
                                         sim_label_time=sim_time,
                                         occupation_label_time=occupation_time,
                                         sim_censored=int(sim_time == args.horizon),
                                         occupation_censored=int(occupation_time == args.horizon)))
        for direction in (0, 1):
            sums = [p[0][direction] for p in path_values]
            counts = [p[1][direction] for p in path_values]
            total_exposure = sum(sums)
            total_switches = sum(counts)
            per_path = [s / n for s, n in zip(sums, counts) if n > 0]
            mean = total_exposure / total_switches if total_switches else math.nan
            if len(per_path) > 1:
                avg = sum(per_path) / len(per_path)
                se = math.sqrt(sum((x - avg) ** 2 for x in per_path) /
                               (len(per_path) - 1) / len(per_path))
            else:
                se = math.nan
            rows.append(dict(model=model, kernel=kernel, M=M,
                             direction="1to2" if direction == 0 else "2to1",
                             reps=args.reps, horizon_per_path=args.horizon,
                             exposure=total_exposure, exits=total_switches,
                             dwell_exposure_per_exit=mean,
                             replicate_se=se,
                             censored_paths=sum(c == 0 for c in counts),
                             seed=args.seed))
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with open("data/paired_paths.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=hit_rows[0].keys())
        writer.writeheader()
        writer.writerows(hit_rows)
    summary = []
    groups = {}
    for row in hit_rows:
        key = (row["model"], row["kernel"], row["M"], row["alpha"], row["direction"])
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        sim_values = [float(r["sim_label_time"]) for r in group]
        occ_values = [float(r["occupation_label_time"]) for r in group]
        ratio = (sum(occ_values) / len(occ_values)) / (sum(sim_values) / len(sim_values)) \
            if sum(sim_values) else math.nan
        boot = []
        brng = random.Random(args.seed + int(key[2]) * 17 + int(float(key[3]) * 1000))
        pairs = list(zip(occ_values, sim_values))
        for _ in range(2000):
            sample = [pairs[brng.randrange(len(pairs))] for _ in pairs]
            if sample and sum(s for _, s in sample):
                boot.append(sum(o for o, _ in sample) / sum(s for _, s in sample))
        boot.sort()
        lo = boot[int(.025 * (len(boot) - 1))] if boot else math.nan
        hi = boot[int(.975 * (len(boot) - 1))] if boot else math.nan
        summary.append(dict(model=key[0], kernel=key[1], M=key[2], alpha=key[3],
                            direction=key[4], paths=len(group), ratio_of_mean_capped_times=ratio,
                            paired_bootstrap_lo=lo, paired_bootstrap_hi=hi,
                            sim_censored=sum(int(r["sim_censored"]) for r in group),
                            occupation_censored=sum(int(r["occupation_censored"]) for r in group),
                            horizon=f"{args.horizon}; right censoring replaced by horizon"))
    with open("data/paired_ratio.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(f"elapsed_seconds={time.monotonic()-start:.6f} rows={len(rows)}")


if __name__ == "__main__":
    main()
