#!/usr/bin/env python3
"""Use the measured pilot curves and elapsed times to define round-six grids."""

import argparse
import math
import numpy as np

from kernels import predicted_length
from nucleation import FORMAL_CAP, HERE, WORKERS, cell_key, load_json, load_rows, save_json, utc
from curve_fit import logistic, proportion


TIMES = (10_000, 30_000, 100_000, 300_000, 1_000_000)
E5_TIMES = (10_000, 100_000, 1_000_000)
BASE_SEED = {"E3": 631700000, "E2": 731700000, "E5": 831700000}
STAGE_OFFSET = {"coarse": 0, "fallback": 20_000_000, "fine": 40_000_000, "formal": 60_000_000,
                "endpoint_pilot": 80_000_000, "refine": 60_000_000}
RETENTION_MIN = 0.20
RETAINED_TARGET = 180
PILOT_REPEATS = 24
FALLBACK = {"a2": "a1p5", "a4": "a3"}


def stage_file(block, stage):
    return HERE / f"{dict(E2='total_rate', E3='drift_shape', E5='kernel_shape')[block]}_{stage}_config.json"


def save_stage(block, stage, cells, **details):
    config = dict(block=block, stage=stage, seed=BASE_SEED[block] + STAGE_OFFSET[stage],
                  workers=WORKERS, cells=cells, planned_utc=utc(), **details)
    save_json(stage_file(block, stage), config)
    return config


def coarse_cells(block, variants):
    models = load_json(HERE / "model_design.json")
    models = models["E3"] | models["E2"]
    times = E5_TIMES if block == "E5" else TIMES
    cells = []
    for variant, model, q in variants:
        for t0 in reversed(times):
            y = models[model]["y"]
            star = predicted_length(t0, q, y)
            lengths = [round(star * s) for s in (0.46, 0.64, 0.76, 0.85, 0.94, 1.06, 1.22)]
            cells.append(dict(variant=variant, model=model, q=q, t0=t0, y=y, ell_star=star,
                              seed_index=len(cells), repeats=PILOT_REPEATS, lengths=lengths))
    return cells


def coarse(block):
    variants = {"E3": [("s_pos", "s_pos", 1.0), ("s_neg", "s_neg", 1.0)],
                "E2": [(name, name, 1.0) for name in ("a4", "a2", "a_const4")],
                "E5": [("q2", "baseline", 2.0), ("q0p5", "baseline", 0.5)]}[block]
    save_stage(block, "coarse", coarse_cells(block, variants))


def pilot_rows(prefix):
    by_cell = {}
    for batch in load_rows(HERE / f"{prefix}_paths.jsonl".replace("e2_", "total_rate_").replace("e3_", "drift_shape_").replace("e5_", "kernel_shape_")):
        by_cell.setdefault(batch["cell"], []).extend(batch["paths"])
    return by_cell


def trial_curve(paths, lengths, endpoint="mc10"):
    retained = [path for path in paths if path["parent"]["kept"]]
    hits = [sum(path["arms"][i][endpoint] for path in retained) for i in range(len(lengths))]
    return len(retained), np.asarray(hits)


def trial_location(lengths, hits, n):
    lengths = np.asarray(lengths)
    x = np.log(lengths)
    mid, slope = logistic(x, hits, n) if n else (math.nan, math.nan)
    if math.isfinite(mid) and x[0] < mid < x[-1]:
        return mid, 2 * math.log(9) / slope
    for index in range(1, len(x)):
        if hits[index - 1] < n / 2 <= hits[index]:
            fraction = (n / 2 - hits[index - 1]) / (hits[index] - hits[index - 1])
            return x[index - 1] + fraction * (x[index] - x[index - 1]), None
    return None, None


def lengths_around(t0, centre, offsets):
    return sorted({min(t0, max(1, round(math.exp(centre + offset)))) for offset in offsets})


def fallback(block):
    assert block == "E2"
    trial = load_json(HERE / "total_rate_coarse_run.json")
    changed = {}
    for key, measurement in trial["cells"].items():
        variant = key.split("/")[0]
        if variant in FALLBACK and measurement["kept"] / measurement["attempted"] < RETENTION_MIN:
            changed[variant] = FALLBACK[variant]
    cells = coarse_cells(block, [(v, v, 1.0) for v in changed.values()])
    save_stage(block, "fallback", cells, replacements=changed)
    print("E2 replacements", changed, flush=True)


def previous_pilots(block):
    prefixes = [f"{block.lower()}_coarse"]
    fallback_stage = stage_file(block, "fallback")
    changed = load_json(fallback_stage)["replacements"] if fallback_stage.exists() else {}
    if changed:
        prefixes.append(f"{block.lower()}_fallback")
    return prefixes, changed


def fine(block):
    prefixes, changed = previous_pilots(block)
    cells, excluded = [], []
    for prefix in prefixes:
        trial = load_json(HERE / f"{prefix}_run.json".replace("e2_", "total_rate_").replace("e3_", "drift_shape_").replace("e5_", "kernel_shape_"))
        by_cell = pilot_rows(prefix)
        for cell in trial["config"]["cells"]:
            key = cell_key(cell)
            paths = by_cell[key]
            n, hits = trial_curve(paths, cell["lengths"])
            retention = proportion(n, len(paths))
            if cell["variant"] in changed:
                excluded.append(dict(cell=key, retention=retention,
                                     reason=f"variant replaced by {changed[cell['variant']]}"))
                continue
            if retention["fraction"] < RETENTION_MIN:
                excluded.append(dict(cell=key, retention=retention, reason="retention < 20%"))
                continue
            lengths = cell["lengths"]
            centre, width = trial_location(lengths, hits, n)
            if centre is None:
                centre = math.log(lengths[-1] * 1.2 if hits[-1] < n / 2 else lengths[0] / 1.2)
            span = float(np.clip(0.75 * (width or 0.22), 0.115, 0.70))
            offsets = np.r_[-span, np.linspace(-0.66 * span, 0.66 * span, 11), span]
            cells.append(dict(cell, seed_index=len(cells),
                              lengths=lengths_around(cell["t0"], centre, offsets),
                              coarse_retention=retention, coarse_hits=hits.tolist()))
    save_stage(block, "fine", cells, excluded=excluded)
    print(f"{block} fine pilot: {len(cells)} cells, excluded {len(excluded)}")


def forecast(cell, paths, measured):
    t0 = cell["t0"]
    parent_cost = np.mean([p["parent"]["cpu_seconds"] for p in paths])
    observed_arms = [arm for p in paths for arm in p["arms"]]
    arm_rate = sum(a["cpu_seconds"] for a in observed_arms) / sum(
        min(t0, 100 * a["ell"]) for a in observed_arms
    )
    total_arm_cost = arm_rate * sum(min(t0, 100 * length) for length in cell["lengths"])
    active_cores = measured["work_cpu_seconds"] / measured["work_seconds"]
    return 1.2 * cell["repeats"] * (parent_cost + total_arm_cost) / active_cores


def formal(block):
    prefixes, _ = previous_pilots(block)
    prefix = f"{block.lower()}_fine"
    prefixes.append(prefix)
    trial = load_json(HERE / f"{prefix}_run.json".replace("e2_", "total_rate_").replace("e3_", "drift_shape_").replace("e5_", "kernel_shape_"))
    by_cell = pilot_rows(prefix)
    cells, excluded = [], trial["config"]["excluded"].copy()
    decisions = []
    for cell in trial["config"]["cells"]:
        key = cell_key(cell)
        paths = by_cell[key]
        lengths = cell["lengths"]
        n, hits = trial_curve(paths, lengths)
        retention = proportion(n, len(paths))
        centre, width = trial_location(lengths, hits, n)
        decisions.append(dict(cell=key, retention=retention, hits=hits.tolist(),
                              ell50_pilot=math.exp(centre) if centre is not None else None,
                              W_pilot=width))
        if retention["fraction"] < RETENTION_MIN:
            excluded.append(dict(cell=key, retention=retention, reason="fine retention < 20%"))
            continue
        if centre is None:
            excluded.append(dict(cell=key, retention=retention, reason="no half-success bracket"))
            continue
        pooled_retention = (cell["coarse_retention"]["count"] + n) / (
            cell["coarse_retention"]["n"] + len(paths)
        )
        repeats = WORKERS * math.ceil(RETAINED_TARGET / (WORKERS * pooled_retention))
        width_guess = 0.31 * (cell["t0"] / 10_000)**(-0.24)
        span = float(np.clip(width or width_guess, 0.035, 0.70))
        if width is None:
            span = min(span, 2.5 * max(np.diff(np.log(lengths[1:-1]))))
        offsets = span * np.r_[-1.3, np.linspace(-0.68, 0.68, 13), 1.3]
        planned = dict(cell, repeats=repeats, lengths=lengths_around(cell["t0"], centre, offsets))
        planned["wall_estimate_seconds"] = forecast(planned, paths, trial["cells"][key])
        cells.append(planned)
    cap = FORMAL_CAP[block]
    selected = cells.copy()

    def estimate(grid):
        return math.ceil(4 + sum(c["wall_estimate_seconds"] for c in grid))

    budget_cuts = []
    while estimate(selected) > cap:
        expensive = max(selected, key=lambda c: c["wall_estimate_seconds"])
        selected.remove(expensive)
        budget_cuts.append(cell_key(expensive))
    save_stage(block, "formal", selected, estimate_seconds=estimate(selected), block_budget_seconds=cap,
               full_estimate_seconds=estimate(cells), pilot_runs=[f"{p}_run.json" for p in prefixes],
               estimate_method="Fine-pilot mean parent CPU + all attempts assigned full branches; "
                               "scale branch CPU by min(t0,100 ell), divide by measured effective CPUs, "
                               "add 20% and 4 s.",
               fine_decisions=decisions, excluded=excluded, budget_cuts=budget_cuts,
               proposed_full_cells=cells)
    for cell in selected:
        print(f"{cell_key(cell)}: {cell['repeats']} attempts, {len(cell['lengths'])} lengths, "
              f"{cell['wall_estimate_seconds']:.1f}s")
    print(f"{block} full estimate {estimate(cells)}s, selected {estimate(selected)}s, cap {cap}s")


def endpoint_pilot(block):
    assert block == "E3"
    main = load_json(stage_file(block, "formal"))
    original = pilot_rows("e3_formal")
    coarse = pilot_rows("e3_coarse")
    cells = []
    for cell in main["cells"]:
        if cell["variant"] != "s_neg":
            continue
        key = cell_key(cell)
        n, hits = trial_curve(original[key], cell["lengths"], "near100")
        if min(hits) < n / 2 < max(hits):
            continue
        lengths = [a["ell"] for a in next(p for p in coarse[key] if p["parent"]["kept"])["arms"]]
        brackets = []
        for endpoint in ("mc100", "near10", "near100"):
            n, hits = trial_curve(coarse[key], lengths, endpoint)
            brackets.extend((a, b) for a, b, x, z in zip(lengths, lengths[1:], hits, hits[1:])
                            if x < n / 2 <= z)
        lo, hi = min(br[0] for br in brackets), max(br[1] for br in brackets)
        grid = np.geomspace(0.95 * lo, 1.05 * hi, 13).round().astype(int).tolist()
        cells.append(dict(cell, seed_index=len(cells), repeats=PILOT_REPEATS, lengths=grid,
                          coarse_brackets=brackets))
    save_stage(block, "endpoint_pilot", cells, motivation="Long and nearest outcomes unbracketed")
    print("E3 separate endpoint pilot:", [cell_key(cell) for cell in cells])


def refine_endpoints(block):
    assert block == "E3"
    main = load_json(stage_file(block, "formal"))
    trial = load_json(HERE / "drift_shape_endpoint_pilot_run.json")
    original = {cell_key(c): c for c in main["cells"]}
    by_cell = pilot_rows("e3_endpoint_pilot")
    cells = []
    excluded = []
    for c in trial["config"]["cells"]:
        key = cell_key(c)
        cell = original[key]
        locations = []
        for endpoint in ("mc100", "near10", "near100"):
            n, hits = trial_curve(by_cell[key], c["lengths"], endpoint)
            centre, width = trial_location(c["lengths"], hits, n)
            if centre is not None:
                width = width or 2 * max(np.diff(np.log(c["lengths"])))
                locations.append((centre, max(0.024, width)))
        if n / len(by_cell[key]) < RETENTION_MIN or not locations:
            excluded.append(key)
            continue
        lo = min(m - 0.78 * w for m, w in locations)
        hi = max(m + 0.78 * w for m, w in locations)
        grid = set(np.exp(np.linspace(lo, hi, 15)).round().astype(int).tolist())
        lengths = sorted(grid.difference(cell["lengths"]))
        updated = dict(cell, lengths=lengths, arm_seed_offset=40, endpoint_locations=locations)
        updated["wall_estimate_seconds"] = forecast(updated, by_cell[key], trial["cells"][key])
        cells.append(updated)
    estimate = math.ceil(4 + sum(c["wall_estimate_seconds"] for c in cells))
    cumulative = main["estimate_seconds"] + estimate
    if cumulative > FORMAL_CAP[block]:
        raise ValueError(f"E3 endpoint refinement cumulative estimate is {cumulative}s")
    save_stage(block, "refine", cells, estimate_seconds=estimate, excluded=excluded,
               prior_estimate_seconds=main["estimate_seconds"],
               pilot_runs=main["pilot_runs"] + ["drift_shape_endpoint_pilot_run.json"])
    print(f"E3 endpoint refinement: {estimate}s, cumulative estimate {cumulative}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=("E3", "E2", "E5"))
    parser.add_argument("stage", choices=("coarse", "fallback", "fine", "formal", "endpoint_pilot", "refine"))
    options = parser.parse_args()
    {"coarse": coarse, "fallback": fallback, "fine": fine, "formal": formal,
     "endpoint_pilot": endpoint_pilot, "refine": refine_endpoints}[options.stage](options.block)


if __name__ == "__main__":
    main()
