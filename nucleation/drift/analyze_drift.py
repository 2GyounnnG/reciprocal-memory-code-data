"""Fit the round-six logistic estimand and compare round-seven parent filters."""

import argparse
import json
import math
from collections import defaultdict

import numpy as np

from analyze import old_paths, readout, fit_curve, combine_replay
from curve_fit import proportion, stat
from nucleation import HERE, cell_key, load_json, load_rows

ENDPOINTS = ("mc10", "mc100")
BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 731681234
HISTORY = HERE.parent / "comparison" / "results.json"
STRICT = {"label": "strict", "kind": "strict", "epsilon": 0.0}


def write_json(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def distribution(paths):
    phi = np.array([p["parent"]["phi_out_fraction"] for p in paths])
    return {
        "quantiles": dict(zip(("min", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"),
                              np.quantile(phi, [0, .1, .25, .5, .75, .9, .95, .99, 1]).tolist())),
        "mean": float(phi.mean()),
        "histogram_0_005_02_05": np.bincount(np.searchsorted([0, .005, .02, .05], phi),
                                            minlength=5).tolist(),
        "strict": proportion(sum(p["parent"]["strict_kept"] for p in paths), len(paths)),
    }


def fit_outcomes(lengths, outcomes, kept, weights, cell):
    weighted = np.vstack((kept, weights * kept))
    totals = weighted.sum(axis=1)
    hits = weighted @ outcomes
    x = np.log(lengths)
    estimates = np.array([fit_curve(x, counts, n) if n else (math.nan, math.nan)
                          for counts, n in zip(hits, totals)])
    values = readout(cell["t0"], cell["q"], cell["y"], cell["ell_star"], estimates[:, 0])
    values["W"] = estimates[:, 1]
    main_count = totals[0]
    result = {name: stat(draws[0], draws[1:]) for name, draws in values.items()}
    result["curve"] = [dict(ell=int(ell), **proportion(k, main_count))
                       for ell, k in zip(lengths, hits[0])]
    result["brackets_half"] = bool(hits[0].min() < main_count / 2 < hits[0].max())
    result["p10_p90_n"] = int(sum((hits[0] >= .1 * main_count) & (hits[0] <= .9 * main_count))) if main_count else 0
    return result, values


def measure(paths, cell, filters, rng):
    lengths = np.asarray(cell["lengths"])
    outcomes = np.zeros((len(paths), len(lengths), 2), dtype=int)
    for i, row in enumerate(paths):
        if row["arms"]:
            arms = sorted(row["arms"], key=lambda a: a["ell"])
            assert np.array_equal([a["ell"] for a in arms], lengths)
            outcomes[i] = [[a[e] for e in ENDPOINTS] for a in arms]
    n = len(paths)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
    rows, draws, cache = {}, {}, {}
    for spec in filters:
        kept = np.array([
            p["parent"].get("strict_kept", p["parent"]["kept"]) if spec["kind"] == "strict"
            else p["parent"]["phi_out_fraction"] <= spec["epsilon"]
            for p in paths
        ])
        assert all(p["arms"] for p, keep in zip(paths, kept) if keep)
        rows[spec["label"]] = dict(
            filter=spec, retention=proportion(kept.sum(), n), endpoints={},
            mc_disagreement=proportion(np.count_nonzero((outcomes[:, :, 0] != outcomes[:, :, 1])[kept]),
                                       kept.sum() * len(lengths)),
        )
        draws[spec["label"]] = {}
        for i, endpoint in enumerate(ENDPOINTS):
            key = kept.tobytes(), outcomes[:, :, i].tobytes()
            if key not in cache:
                cache[key] = fit_outcomes(lengths, outcomes[:, :, i], kept, weights, cell)
            fit, fitted_draws = cache[key]
            rows[spec["label"]]["endpoints"][endpoint] = fit
            draws[spec["label"]][endpoint] = fitted_draws
        delta = draws[spec["label"]]["mc100"]["w50"] - draws[spec["label"]]["mc10"]["w50"]
        rows[spec["label"]]["delta_mc100_minus_mc10_w50"] = stat(delta[0], delta[1:])
    return rows, draws


def read_paths(config):
    grouped = defaultdict(list)
    for batch in load_rows(HERE / config["paths"].replace("p3_formal", "single_minimum").replace("p3_refine", "single_minimum_refinement")):
        grouped[batch["cell"]].extend(batch["paths"])
    for cell in config["cells"]:
        paths = grouped[cell_key(cell)]
        assert sorted(p["parent"]["rep"] for p in paths) == list(range(cell["repeats"]))
        for path in paths:
            parent = path["parent"]
            seed = config["seed"] + cell["seed_index"] * 1_000_000 + 100 * parent["rep"]
            assert parent["parent_seed"] == seed
            assert [a["arm_seed"] for a in path["arms"]] == [
                seed + cell.get("arm_seed_offset", 0) + i for i in range(1, len(path["arms"]) + 1)
            ]
    return grouped


def difference(first, second, measure_name):
    delta = first[measure_name] - second[measure_name]
    return stat(delta[0], delta[1:])


def slope(high, low, hi, lo):
    return np.log(high["ell50"] / low["ell50"]) / math.log(hi / lo)


def series_slopes(series, historical):
    output = []
    for (variant, label, endpoint), entries in series.items():
        times = sorted(entries)
        for lo, hi in zip(times, times[1:]):
            values = slope(entries[hi][1], entries[lo][1], hi, lo)
            starred = math.log(entries[hi][0]["ell_star"] / entries[lo][0]["ell_star"]) / math.log(hi / lo)
            item = dict(variant=variant, filter=label, endpoint=endpoint, times=[lo, hi],
                        slope=stat(values[0], values[1:]), finite_star_slope=starred)
            if lo in historical and hi in historical:
                ref = slope(historical[hi][endpoint], historical[lo][endpoint], hi, lo)
                delta = values - ref
                item["delta_vs_historical_q1"] = stat(delta[0], delta[1:])
            output.append(item)
    return output


def analyze(config_path, refinement_path=None):
    config = load_json(config_path)
    grouped = read_paths(config)
    refinement = load_json(refinement_path) if refinement_path else None
    if refinement:
        added = read_paths(refinement)
        supplements = {cell_key(c): c for c in refinement["cells"]}
    rng = np.random.default_rng(config.get("bootstrap_seed", BOOTSTRAP_SEED))
    filters = config["analysis_filters"]
    if config["block"] == "P0":
        filters = [STRICT, *filters]
    historic_rows = load_json(HISTORY)["baseline"]
    historic_paths = old_paths() if config["stage"].startswith("formal") else {}
    historical = {}
    for t0 in sorted({c["t0"] for c in config["cells"]}):
        if t0 in historic_paths:
            old = historic_rows[str(t0)]
            _, draws = measure(historic_paths[t0], old, [STRICT], rng)
            historical[t0] = draws["strict"]

    cells, series, flags, p0_checks = [], defaultdict(dict), [], []
    for cell in config["cells"]:
        key = cell_key(cell)
        paths = grouped[key]
        if refinement and key in added:
            paths = combine_replay(paths, added[key])
            cell = dict(cell, lengths=sorted(cell["lengths"] + supplements[key]["lengths"]))
        measured, draws = measure(paths, cell, filters, rng)
        item = dict(cell, phi_out=distribution(paths), results=measured)
        t0 = cell["t0"]
        for label, row in measured.items():
            delta = row["delta_mc100_minus_mc10_w50"]
            if delta["value"] is not None and abs(delta["value"]) > .003:
                flags.append(dict(cell=key, filter=label, **delta))
            for endpoint in ENDPOINTS:
                series[cell["variant"], label, endpoint][t0] = cell, draws[label][endpoint]
        if t0 in historical:
            item["historical_comparisons"] = {}
            for label in draws:
                item["historical_comparisons"][label] = {}
                for endpoint in ENDPOINTS:
                    current, ref = draws[label][endpoint], historical[t0][endpoint]
                    width = current["W"] / ref["W"]
                    item["historical_comparisons"][label][endpoint] = {
                        "delta_ell50": difference(current, ref, "ell50"),
                        "width_ratio": stat(width[0], width[1:]),
                    }
        if config["block"] == "P0":
            item["paired_differences"] = []
            for endpoint in ENDPOINTS:
                if t0 in historical:
                    old = historic_rows[str(t0)]["endpoints"]["mc10"]["ell50"]["ci95"]
                    new = measured["eps=0"]["endpoints"][endpoint]["ell50"]["ci95"]
                    p0_checks.append(dict(t0=t0, endpoint=endpoint, check="marginal interval overlap",
                                          passed=bool(new and max(new[0], old[0]) <= min(new[1], old[1]))))
                labels = list(draws)
                for i, first in enumerate(labels):
                    for second in labels[i + 1:]:
                        a, b = draws[second][endpoint], draws[first][endpoint]
                        pairing = dict(endpoint=endpoint, first=first, second=second,
                                       delta_ell50=difference(a, b, "ell50"),
                                       delta_w50=difference(a, b, "w50"))
                        item["paired_differences"].append(pairing)
                        if first == "strict" and second != "eps=0":
                            gap = pairing["delta_w50"]["value"]
                            p0_checks.append(dict(t0=t0, endpoint=endpoint, check=second,
                                                  passed=gap is not None and abs(gap) <= .003))
        cells.append(item)
    result = dict(block=config["block"], stage=config["stage"], seed=config["seed"],
                  bootstrap_seed=config.get("bootstrap_seed", BOOTSTRAP_SEED),
                  bootstrap_count=BOOTSTRAPS, cells=cells, endpoint_flags=flags,
                  slopes=series_slopes(series, historical), p0_checks=p0_checks)
    write_json(HERE / config["analysis_output"].replace("p3_formal", "single_minimum").replace("p3_refine", "single_minimum_refinement"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--refinement")
    args = parser.parse_args()
    analyze(args.config, args.refinement)
