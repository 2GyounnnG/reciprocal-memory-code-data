"""Fit the same conditional success curves and resample complete parents."""

import csv
import math
from collections import defaultdict

import numpy as np

from curve_fit import ENDPOINTS, logistic, proportion, stat
from kernels import exact_mass, predicted_length
from nucleation import HERE, cell_key, load_json, load_rows, save_json
from plan_grid import E5_TIMES, TIMES


BASELINE_DIR = HERE.parent / "baseline" / "extension"
THIRD_DIR = HERE.parent / "baseline" / "initial"
BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 631681234
ENDPOINT_BOOTSTRAP_SEED = 631681235
BLOCKS = ("E3", "E2", "E5")


def old_paths():
    cohorts = {}
    for prefix in ("formal_lower", "formal_top_first", "formal_top_second", "formal_refinement"):
        if prefix != "formal_refinement":
            with (THIRD_DIR / f"{prefix}_parents.csv").open(newline="") as handle:
                for row in csv.DictReader(handle):
                    seed = int(row["parent_seed"])
                    assert seed not in cohorts
                    cohorts[seed] = {"parent": {"t0": int(row["t0"]), "parent_seed": seed,
                                                "kept": bool(int(row["kept"]))}, "arms": []}
        with (THIRD_DIR / f"{prefix}_arms.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                arm = {name: int(row[name]) for name in ENDPOINTS}
                cohorts[int(row["parent_seed"])]["arms"].append(
                    dict(arm, ell=float(row["ell"]), arm_seed=int(row["arm_seed"]))
                )
    grouped = defaultdict(list)
    for row in cohorts.values():
        grouped[row["parent"]["t0"]].append(row)
    for batch in load_rows(BASELINE_DIR / "formal_extension_paths.jsonl"):
        for row in batch["paths"]:
            grouped[row["parent"]["t0"]].append(row)
    return grouped


def fit_curve(log_x, counts, n):
    half, slope = logistic(log_x, counts, n)
    if not (log_x[0] <= half <= log_x[-1]):
        return math.nan, math.nan
    return half, 2 * math.log(9) / slope


def readout(t0, q, y, ell_star, log_ell):
    ell = np.exp(log_ell)
    z = np.full_like(ell, np.nan)
    d = np.full_like(ell, np.nan)
    for i in np.flatnonzero(np.isfinite(ell)):
        z[i] = exact_mass(t0 + ell[i], q)
        d[i] = exact_mass(ell[i], q)
    return dict(ell50=ell, Z=z, w50=d / z, c=d - y * z, ell50_over_star=ell / ell_star)


def estimate_cell(paths, cell, rng):
    kept = [p for p in paths if p["parent"]["kept"]]
    n = len(kept)
    lengths = np.array(sorted(a["ell"] for a in kept[0]["arms"]))
    if "lengths" in cell:
        assert np.array_equal(lengths, cell["lengths"])
    data = []
    for path in kept:
        arms = sorted(path["arms"], key=lambda a: a["ell"])
        assert np.array_equal([a["ell"] for a in arms], lengths)
        data.append([[a[name] for name in ENDPOINTS] for a in arms])
    data = np.asarray(data)
    disagree = np.any(data != data[:, :, :1], axis=2)
    parent_seeds = [p["parent"]["parent_seed"] for p in paths]
    arm_seeds = [a["arm_seed"] for p in kept for a in p["arms"]]
    assert len(set(parent_seeds + arm_seeds)) == len(parent_seeds) + len(arm_seeds)
    summary = dict(t0=cell["t0"], variant=cell["variant"], q=cell["q"], y=cell["y"],
                   ell_star=cell["ell_star"], lengths=lengths.tolist(),
                   retention=proportion(n, len(paths)), parent_seed_bounds=[min(parent_seeds), max(parent_seeds)],
                   arm_seed_bounds=[min(arm_seeds), max(arm_seeds)], branches=len(arm_seeds),
                   endpoint_disagreement=proportion(int(disagree.sum()), len(arm_seeds)), endpoints={})
    indices = rng.integers(0, n, (BOOTSTRAPS, n))
    x = np.log(lengths)
    draws_by_endpoint = {}
    for index, endpoint in enumerate(ENDPOINTS):
        outcomes = data[:, :, index]
        if index > 0 and np.array_equal(outcomes, data[:, :, 0]):
            summary["endpoints"][endpoint] = dict(same_outcomes_as=ENDPOINTS[0])
            draws_by_endpoint[endpoint] = draws_by_endpoint[ENDPOINTS[0]]
            continue
        counts = outcomes.sum(axis=0)
        estimates = np.array([fit_curve(x, hits, n) for hits in
                              np.vstack((counts, outcomes[indices].sum(axis=1)))])
        quantities = readout(cell["t0"], cell["q"], cell["y"], cell["ell_star"], estimates[:, 0])
        quantities["W"] = estimates[:, 1]
        result = {name: stat(v[0], v[1:]) for name, v in quantities.items()}
        result["curve"] = [dict(ell=ell, **proportion(hits, n)) for ell, hits in zip(lengths.tolist(), counts)]
        result["p10_p90_n"] = int(np.count_nonzero((counts >= 0.1 * n) & (counts <= 0.9 * n)))
        result["brackets_half"] = bool(np.min(counts) < n / 2 < np.max(counts))
        summary["endpoints"][endpoint] = result
        draws_by_endpoint[endpoint] = quantities
    return summary, draws_by_endpoint


def adjacent_slopes(rows, replications):
    times = sorted(int(t) for t in rows)
    result = []
    for lo, hi in zip(times[:-1], times[1:]):
        a, b = replications[str(lo)]["ell50"], replications[str(hi)]["ell50"]
        slope = np.log(b / a) / math.log(hi / lo)
        ell_a, ell_b = rows[str(lo)]["ell_star"], rows[str(hi)]["ell_star"]
        result.append(dict(times=[lo, hi], finite_star_slope=math.log(ell_b / ell_a) / math.log(hi / lo),
                           **stat(slope[0], slope[1:])))
    return result


def timing(run):
    work = run["work_seconds"]
    wall = run["last_invocation"]["wall_seconds"]
    return dict(wall=wall, work=work, effective_cores=run["work_cpu_seconds"] / work,
                proposals_per_s=sum(c["proposals"] for c in run["cells"].values()) / work,
                frozen_points_per_s=sum(c["frozen_points"] for c in run["cells"].values()) / work)


def run_summary(block):
    result = {}
    for stage in ("coarse", "fallback", "fine", "formal", "endpoint_pilot", "refine"):
        path = HERE / f"{dict(E2='total_rate', E3='drift_shape', E5='kernel_shape')[block]}_{stage}_run.json"
        if not path.exists():
            continue
        run = load_json(path)
        result[stage] = dict(**timing(run), start_utc=run["start_utc"], end_utc=run["end_utc"],
                             seed_base=run["config"]["seed"],
                             cells={key: dict(retention=proportion(c["kept"], c["attempted"]),
                                              work_seconds=c["work_seconds"],
                                              effective_cores=c["work_cpu_seconds"] / c["work_seconds"],
                                              proposals_per_s=c["proposals"] / c["work_seconds"],
                                              frozen_points_per_s=c["frozen_points"] / c["work_seconds"])
                                    for key, c in run["cells"].items()})
    return result


def matched_comparisons(block, series, draws, baseline_rows, baseline_draws, model_data):
    result = {}
    for name, cells in series.items():
        keys = sorted(cells, key=int)
        common = [t0 for t0 in keys if t0 in baseline_rows]
        if block == "E5":
            common = [t0 for t0 in common if int(t0) in E5_TIMES]
        result[name] = dict(cells={}, slopes=[])
        for t0 in common:
            x, ref = draws[name][t0], baseline_draws[t0]
            delta_w = x["w50"] - ref["w50"]
            delta_c = x["c"] - ref["c"]
            row = {"delta_w50": stat(delta_w[0], delta_w[1:]),
                   "delta_c": stat(delta_c[0], delta_c[1:])}
            if block == "E2":
                base, variant = model_data["E3"]["baseline"], model_data["E2"][name]
                raw = x["W"] / ref["W"]
                a_ratio_j1 = math.sqrt(variant["a_j1"] / base["a_j1"])
                a_ratio_mc = math.sqrt(variant["a_mc"] / base["a_mc"])
                row.update(width_ratio=stat(raw[0], raw[1:]),
                           sqrt_a_ratio_j1=a_ratio_j1, sqrt_a_ratio_mc=a_ratio_mc,
                           width_over_sqrt_a_j1=stat(raw[0] / a_ratio_j1, raw[1:] / a_ratio_j1))
            result[name]["cells"][t0] = row
        for lo, hi in zip(common[:-1], common[1:]):
            denominator = math.log(int(hi) / int(lo))
            a = np.log(draws[name][hi]["ell50"] / draws[name][lo]["ell50"]) / denominator
            b = np.log(baseline_draws[hi]["ell50"] / baseline_draws[lo]["ell50"]) / denominator
            delta = a - b
            result[name]["slopes"].append(dict(times=[int(lo), int(hi)],
                                                baseline_slope=stat(b[0], b[1:]),
                                                delta_slope=stat(delta[0], delta[1:])))
    return result


def new_paths(block, stage="formal"):
    prefix = f"{dict(E2='total_rate', E3='drift_shape', E5='kernel_shape')[block]}_{stage}"
    config = load_json(HERE / f"{prefix}_config.json")
    by_cell = defaultdict(list)
    all_seeds = set()
    for batch in load_rows(HERE / f"{prefix}_paths.jsonl"):
        for row in batch["paths"]:
            parent = row["parent"]
            p = parent["parent_seed"]
            seeds = [p, *(a["arm_seed"] for a in row["arms"])]
            assert len(seeds) == len(set(seeds)) and not all_seeds.intersection(seeds)
            all_seeds.update(seeds)
            by_cell[batch["cell"]].append(row)
    return config, by_cell


def combine_replay(original, added):
    old = {r["parent"]["parent_seed"]: r for r in original}
    new = {r["parent"]["parent_seed"]: r for r in added}
    assert old.keys() == new.keys()
    combined = []
    for seed, row in old.items():
        replay = new[seed]
        assert all(value == replay["parent"][field]
                   for field, value in row["parent"].items() if field != "cpu_seconds")
        assert not ({a["ell"] for a in row["arms"]} & {a["ell"] for a in replay["arms"]})
        combined.append(dict(row, arms=row["arms"] + replay["arms"]))
    return combined


def endpoint_refinement(by_cell, original_rows, original_draws):
    config, added = new_paths("E3", "refine")
    rng = np.random.default_rng(ENDPOINT_BOOTSTRAP_SEED)
    rows = dict(original_rows)
    all_draws = dict(original_draws)
    for cell in config["cells"]:
        key = cell_key(cell)
        sample = combine_replay(by_cell[key], added[key])
        spec = {k: v for k, v in cell.items() if k != "lengths"}
        row, draws = estimate_cell(sample, spec, rng)
        rows[str(cell["t0"])] = row
        all_draws[str(cell["t0"])] = draws
    alt_slopes = {}
    for name in ("mc100", "near10", "near100"):
        alt_slopes[name] = adjacent_slopes(rows, {time: draws[name] for time, draws in all_draws.items()})
    return dict(seed=ENDPOINT_BOOTSTRAP_SEED, added_estimate_seconds=config["estimate_seconds"],
                refined_t0=[c["t0"] for c in config["cells"]], series=rows, slopes=alt_slopes)


def save_derived(path, data):
    if path.exists():
        if load_json(path) != data:
            raise ValueError(f"Recomputed content differs from {path}.")
    else:
        save_json(path, data)


def bootstrap():
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    model_data = load_json(HERE / "model_design.json")
    model_data["E5"] = {
        str(q): load_json(HERE / f"kernel_q{q:g}.json") for q in (2.0, 0.5, 1.0)
    }
    model_data["E2_replacements"] = load_json(HERE / "total_rate_fallback_config.json")["replacements"]
    model_data["runtime_validation"] = load_json(HERE / "validation_runtime.json")
    save_derived(HERE / "models.json", model_data)
    y = model_data["E3"]["baseline"]["y"]
    baseline, base_draws = {}, {}
    reference = load_json(BASELINE_DIR / "baseline_analysis.json")["cells"]
    for time, paths in sorted(old_paths().items()):
        cell = dict(t0=time, variant="baseline", q=1.0, y=y, ell_star=predicted_length(time, 1, y))
        row, draws = estimate_cell(paths, cell, rng)
        old = reference[str(time)]
        assert math.isclose(row["endpoints"]["mc10"]["ell50"]["value"],
                            old["endpoints"]["mc10"]["ell50"]["value"], rel_tol=1e-7)
        baseline[str(time)], base_draws[str(time)] = row, draws["mc10"]
    result = dict(bootstrap_count=BOOTSTRAPS, bootstrap_seed=BOOTSTRAP_SEED, primary="mc10",
                  baseline_sources=["../round3/sims/n1_formal_*", "../round3/sims/n1_refine_formal_*",
                                    "../round4/sims/h1_formal_paths.jsonl"],
                  baseline=baseline, baseline_slopes=adjacent_slopes(baseline, base_draws), blocks={})
    for block in BLOCKS:
        config, by_cell = new_paths(block)
        series = defaultdict(dict)
        draws = defaultdict(dict)
        negative_draws = {}
        for cell in config["cells"]:
            paths = by_cell[cell_key(cell)]
            assert len(paths) == cell["repeats"]
            assert all(p["parent"]["parent_seed"] == config["seed"] + cell["seed_index"] * 1_000_000
                       + 100 * p["parent"]["rep"] for p in paths)
            row, boot = estimate_cell(paths, cell, rng)
            row["seed_base"] = config["seed"]
            row["seed_index"] = cell["seed_index"]
            row["wall_estimate_seconds"] = cell["wall_estimate_seconds"]
            series[cell["variant"]][str(cell["t0"])] = row
            draws[cell["variant"]][str(cell["t0"])] = boot["mc10"]
            if block == "E3" and cell["variant"] == "s_neg":
                negative_draws[str(cell["t0"])] = boot
        slopes = {v: adjacent_slopes(rows, draws[v]) for v, rows in series.items()}
        result["blocks"][block] = dict(
            series=series, slopes=slopes,
            matched=matched_comparisons(block, series, draws, baseline, base_draws, model_data),
            timing=run_summary(block), exclusions=config["excluded"],
            full_estimate_seconds=config["full_estimate_seconds"], estimate_seconds=config["estimate_seconds"],
            budget_cuts=config["budget_cuts"], proposed_t0=list(E5_TIMES if block == "E5" else TIMES))
        if block == "E3":
            result["blocks"][block]["endpoint_refinement"] = endpoint_refinement(
                by_cell, series["s_neg"], negative_draws
            )
    save_derived(HERE / "results.json", result)


if __name__ == "__main__":
    bootstrap()
