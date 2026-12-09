"""Round 10: audit archived exposures, compare kernels, and score holdouts."""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize_scalar, brentq
from scipy.stats import chi2


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tables"
OLD = HERE.parent / "historical" / "sims"
N_BOOT = 8000
BOOT_SEED = 1020261209
LABELS = {4: "r25_w6", 5: "r40_w6"}
SERIES = ("asym12", "asym21", "sym")
Y = dict(zip(SERIES, (0.743443, 0.869403, 0.828791)))
CHAINS = {"recip": ((5, 10, 20, 40, 80), (7, 14, 28, 56)),
          "equal": ((3, 6, 12, 24, 48), (4, 8, 16, 32, 64))}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tail_bounds(label, exposure):
    """Bounds for the one final dwell, including when it is also the first."""
    first = label["first_phase"]
    counts = np.array(label["switches"])
    risk = np.array(label["incident_observed_time"], dtype=float)
    observed = risk.copy()
    if first >= 0:
        observed[first] += label["first_duration"]
    assert np.array_equal(exposure, observed)
    lower = np.zeros(2)
    upper = np.zeros(2)
    if first < 0:
        return lower, upper
    end = (first + counts.sum()) % 2
    if "final_duration" in label:
        lower[end] = upper[end] = label["final_duration"]
    elif not counts.sum():
        lower[end] = upper[end] = label["first_duration"]
    else:
        incident_exits = counts[end] - int(first == end)
        upper[end] = risk[end] - 0.5 * incident_exits
        lower[end] = risk[end] if incident_exits == 0 else 0.5
        # Any observed switch at/after the midpoint implies a final tail
        # lying wholly within the second half of the observation window.
        if sum(label["half_switches"][1]):
            upper[end] = min(upper[end], label["half_exposure"][1][end])
    assert 0.5 <= lower[end] <= upper[end] <= exposure[end]
    return lower, upper


def historic():
    for model in (0, 1):
        for m in (5, 10, 20, 40, 80, 150, 300):
            files = [OLD / f"u1_formal_{model}_{m}.jsonl"]
            files += sorted(OLD.glob(f"u1_add{model}_{m}_*.jsonl"))
            yield ("recip", model, m), "round8", files


def new_cells():
    for path in sorted(HERE.glob("data_*_*_*.jsonl")):
        _, kernel, model, m = path.stem.split("_")
        yield (kernel, int(model), int(m)), "round10", [path]


def summarize(key, source, files, label_index, old):
    kernel, model, m = key
    batches = [read_rows(path) for path in files]
    runs = [run for batch in batches for run in batch]
    assert len({r["seed"] for r in runs}) == len(runs)
    rng = np.random.default_rng([BOOT_SEED, int(kernel == "equal"), model, m])
    weights = np.empty((N_BOOT, len(runs)), dtype=np.int16)
    spans = np.array([r["span"] for r in runs])
    for span in np.unique(spans):
        indices = np.flatnonzero(spans == span)
        n = len(indices)
        weights[:, indices] = rng.multinomial(n, np.full(n, 1/n), size=N_BOOT)

    labels = [r["labels"][label_index if source == "round8" else label_index-4] for r in runs]
    exits = np.array([record["switches"] for record in labels])
    exposure = np.array([np.sum(record["half_exposure"], axis=0) for record in labels])
    risk = np.array([record["incident_observed_time"] for record in labels])
    start = np.array([record["starts"] for record in labels])
    first = np.array([record["first_phase"] for record in labels])
    duration = np.array([record["first_duration"] for record in labels])
    censored = np.array([tail_bounds(r, e) for r, e in zip(labels, exposure)])
    first_exits = (first[:, None] == np.arange(2)) & (exits > 0)
    for series, directions in [(("asym12" if k == 0 else "asym21"), [k]) for k in (0, 1)] + (
        [("sym", [0, 1])] if model else []
    ):
        if model and series != "sym":
            series = f"sym{12 if directions == [0] else 21}"
        n_path = exits[:, directions].sum(axis=1)
        s_path = exposure[:, directions].sum(axis=1)
        n = n_path.sum()
        s = s_path.sum()
        first_selected = np.isin(first, directions)
        incident_n = n - first_exits[:, directions].sum()
        incident_s = risk[:, directions].sum()
        starts = start[:, directions].sum()
        tail_min, tail_max = censored[:, :, directions].sum(axis=(0, 2))
        half = np.array([r["half_switches"] for r in labels])[:, :, directions].sum(axis=(0, 2))
        old_dir = None
        if source == "round8" and len(directions) == 1:
            old_model = "symmetric" if model else "base"
            old_dir = old["models"][old_model][str(m)]["labels"][label_index]["directions"][directions[0]]
            assert old_dir["switches"] == n and old_dir["exposure"] == s
            if n >= 30:
                assert math.isclose(old_dir["tau"]["value"], s/n, rel_tol=1e-14)
        prior = old_dir.get("tau") if old_dir else None
        draws = None
        ci = (None, None)
        if n >= 30:
            boot_n = weights.astype(float) @ n_path
            boot_s = weights.astype(float) @ s_path
            with np.errstate(divide="ignore", invalid="ignore"):
                draws = np.log(boot_s / boot_n)
            ci = np.quantile(draws[np.isfinite(draws)], [.025, .975])
        row = dict(
            kernel=kernel, series=series, label=LABELS[label_index], M=m, source=source,
            files=";".join(p.name for p in files), paths=len(runs),
            seed_ranges=";".join(f"{batch[0]['seed']}+{len(batch)}" for batch in batches),
            span_counts=";".join(f"{span}:{np.count_nonzero(spans == span)}" for span in np.unique(spans)),
            n=n, n_first_half=half[0], n_second_half=half[1], S=s,
            tau=s/n if n >= 30 else None,
            exact_lo=2*s/chi2.ppf(.975, 2*n+2) if n >= 30 else None,
            exact_hi=2*s/chi2.ppf(.025, 2*n) if n >= 30 else None,
            boot_lo=np.exp(ci[0]) if n >= 30 else None,
            boot_hi=np.exp(ci[1]) if n >= 30 else None,
            boot_valid=np.isfinite(draws).sum() if draws is not None else None,
            round8_lo=prior["ci95"][0] if prior else None,
            round8_hi=prior["ci95"][1] if prior else None,
            lower_95=2*s/chi2.ppf(.95, 2*n+2) if n < 30 and s > 0 else None,
            grid_lower=0.5 if n < 30 else None,
            first_labels=first_selected.sum(),
            first_exits=n-incident_n,
            first_S=duration[first_selected].sum(),
            incident_n=incident_n, incident_S=incident_s, incident_starts=starts,
            incident_tau=incident_s/incident_n if incident_n >= 30 else None,
            incident_sample_lower=incident_s/starts if n < 30 and starts else None,
            residual_sample_lower=duration[first_selected].mean() if n < 30 and first_selected.any() else None,
            tail_S_min=tail_min, tail_S_max=tail_max,
            censored_fraction_min=tail_min/s if s else None,
            censored_fraction_max=tail_max/s if s else None,
        )
        yield row, draws


def ratio_rows(cells, chains):
    for (kernel, series, label), sizes in cells.items():
        if series not in SERIES:
            continue
        for chain in chains[kernel]:
            for triple in zip(chain, chain[1:], chain[2:]):
                if not all(m in sizes and sizes[m][0]["tau"] is not None for m in triple):
                    continue
                rows, samples = zip(*(sizes[m] for m in triple))
                log_t = np.log([r["tau"] for r in rows])
                for kappa in (0, 1):
                    da, db = np.diff(log_t) - kappa * math.log(2)
                    ba, bb = np.diff(np.array(samples), axis=0) - kappa * math.log(2)
                    mask = np.isfinite(ba) & np.isfinite(bb)
                    ba, bb = ba[mask], bb[mask]
                    dlo, dhi = np.quantile(ba, [.025, .975])
                    lo = hi = None
                    if not dlo <= 0 <= dhi:
                        quotient = bb[ba != 0] / ba[ba != 0]
                        lo, hi = np.quantile(quotient, [.025, .975])
                    yield dict(kernel=kernel, series=series, label=label, kappa=kappa,
                               M0=triple[0], M1=triple[1], M2=triple[2],
                               log_min=min(log_t), log_max=max(log_t), log_center=log_t[1],
                               delta1=da, delta2=db, R=db/da if da else None, lo=lo, hi=hi,
                               denom_lo=dlo, denom_hi=dhi, bootstrap_valid=mask.sum(),
                               bootstrap_positive_denominator=(ba > 0).mean())


def comparisons(ratios):
    eq = [r for r in ratios if r["kernel"] == "equal" and r["kappa"] == 0]
    rec = [r for r in ratios if r["kernel"] == "recip" and r["kappa"] == 0]
    lookup = {(r["kernel"], r["series"], r["label"], r["M0"], r["kappa"]): r for r in ratios}
    for e in eq:
        for r in rec:
            if (e["series"], e["label"]) != (r["series"], r["label"]):
                continue
            lo, hi = max(e["log_min"], r["log_min"]), min(e["log_max"], r["log_max"])
            if lo >= hi:
                continue
            e1 = lookup["equal", e["series"], e["label"], e["M0"], 1]
            r1 = lookup["recip", r["series"], r["label"], r["M0"], 1]
            compatible = []
            above = overlap = False
            if e["lo"] is not None and r["lo"] is not None:
                above = e["lo"] > r["hi"]
                overlap = max(e["lo"], r["lo"]) <= min(e["hi"], r["hi"])
                for k, (a, b) in enumerate(((e, r), (e1, r1))):
                    if a["lo"] is not None and b["hi"] is not None and a["lo"] <= 2 <= a["hi"] and b["hi"] < 2:
                        compatible.append(k)
            verdict = "support" if above and compatible else "exclude" if overlap else "undetermined"
            yield dict(series=e["series"], label=e["label"], equal_M0=e["M0"], recip_M0=r["M0"],
                       overlap_log_lo=lo, overlap_log_hi=hi,
                       equal_log_center=e["log_center"], recip_log_center=r["log_center"],
                       equal_R0=e["R"], equal_raw_lo=e["lo"], equal_raw_hi=e["hi"],
                       recip_R0=r["R"], recip_raw_lo=r["lo"], recip_raw_hi=r["hi"],
                       equal_R1=e1["R"], equal_adj_lo=e1["lo"], equal_adj_hi=e1["hi"],
                       recip_R1=r1["R"], recip_adj_lo=r1["lo"], recip_adj_hi=r1["hi"],
                       compatible_kappas=";".join(map(str, compatible)), verdict=verdict)


def linear_fit(g, m, adjusted, halfwidth, mask):
    # Center and normalize the feature to handle powers close to zero stably.
    center = g[mask].mean()
    scale = np.ptp(g[mask])
    design = np.column_stack(((g-center)/scale, np.ones(len(m))))
    sigma = halfwidth[mask]
    coefficients = np.linalg.lstsq(design[mask]/sigma[:, None], adjusted[mask]/sigma, rcond=None)[0]
    return design @ coefficients


def fits(cells):
    hold, loo, free = [], [], []
    for (kernel, series, label), sizes in cells.items():
        if series not in SERIES:
            continue
        rows = [r for _, (r, _) in sorted(sizes.items()) if r["tau"] is not None]
        m = np.array([r["M"] for r in rows], dtype=float)
        ln_m = np.log(m)
        log_t = np.log([r["tau"] for r in rows])
        h = np.log([r["exact_hi"]/r["exact_lo"] for r in rows])/2
        train = np.arange(len(rows)) < len(rows)-2
        if train.sum() < 2:
            for kappa in (0, 1):
                loo.append(dict(kernel=kernel, series=series, label=label, kappa=kappa,
                                shape="insufficient_cells", loo_log_mse=None, holdout_sigma_rmse=None,
                                train_M=";".join(str(int(x)) for x in m[train]),
                                holdout_M=";".join(str(int(x)) for x in m[~train])))
        for kappa in (0, 1):
            adj = log_t - kappa * ln_m
            if train.sum() >= 2:
                for name, g in [("M", m), ("power", m**Y[series]), ("power_log2", m**Y[series]/ln_m**2)]:
                    p = linear_fit(g, m, adj, h, train) + kappa * ln_m
                    error = (p-log_t)/h
                    errors_loo = []
                    for i in range(len(m)):
                        mask = np.arange(len(m)) != i
                        errors_loo.append(linear_fit(g, m, adj, h, mask)[i]-adj[i])
                    loo.append(dict(kernel=kernel, series=series, label=label, kappa=kappa, shape=name,
                                    loo_log_mse=np.mean(np.square(errors_loo)),
                                    holdout_sigma_rmse=np.sqrt(np.mean(error[~train]**2)),
                                    train_M=";".join(str(int(x)) for x in m[train]),
                                    holdout_M=";".join(str(int(x)) for x in m[~train])))
                    for i in np.flatnonzero(~train):
                        hold.append(dict(kernel=kernel, series=series, label=label, kappa=kappa, shape=name,
                                         M=int(m[i]), pred_log=p[i], obs_log=log_t[i], log_ci_halfwidth=h[i],
                                         error_halfwidths=error[i], pred_tau=np.exp(p[i]), obs_tau=rows[i]["tau"]))
            if len(m) < 4:
                free.append(dict(kernel=kernel, series=series, label=label, kappa=kappa, gamma=None,
                                 lo=None, hi=None, chi2=None, dof=len(m)-3, status="insufficient_cells"))
                continue
            sigma = h / 1.959963984540054
            all_rows = np.ones(len(m), dtype=bool)

            def objective(gamma):
                g = np.expm1(gamma*(ln_m-ln_m.mean()))/gamma if gamma else ln_m
                p = linear_fit(g, m, adj, sigma, all_rows)
                return np.sum(((p-adj)/sigma)**2)

            grid = np.linspace(-12, 12, 241)
            losses = np.array([objective(g) for g in grid])
            idx = losses.argmin()
            result = minimize_scalar(objective, bounds=(grid[max(0, idx-1)], grid[min(len(grid)-1, idx+1)]),
                                     method="bounded")
            target = result.fun + chi2.ppf(.95, 1)

            def limit(points):
                previous = result.x
                for x in points:
                    if objective(x) >= target:
                        return brentq(lambda g: objective(g)-target, *sorted([previous, x]))
                    previous = x
                return None

            lo = limit(grid[grid < result.x][::-1])
            hi = limit(grid[grid > result.x])
            free.append(dict(kernel=kernel, series=series, label=label, kappa=kappa, gamma=result.x,
                             lo=lo, hi=hi, chi2=result.fun, dof=len(m)-3,
                             status="profile95" if lo is not None and hi is not None else "profile_open_in_search"))
    return hold, loo, free


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("z0", "full", "z3_pilot", "z3"))
    args = parser.parse_args()
    started = time.monotonic()
    if args.stage.startswith("z3"):
        cells = {}
        for kernel in CHAINS:
            for series in SERIES:
                with (OUT / f"{kernel}_{series}.csv").open() as stream:
                    for row in csv.DictReader(stream):
                        row["M"] = int(row["M"])
                        for field in ("tau", "exact_lo", "exact_hi"):
                            row[field] = float(row[field]) if row[field] else None
                        cells.setdefault((kernel, series, row["label"]), {})[row["M"]] = row, None
        if args.stage == "z3_pilot":
            key = ("recip", "asym12", LABELS[4])
            cells = {key: cells[key]}
        fit_start = time.monotonic()
        results = fits(cells)
        fit_seconds = time.monotonic()-fit_start
        if args.stage == "z3":
            for name, result in zip(("z3_holdout", "z3_loo", "z3_gamma"), results):
                write_csv(name, result)
        print(json.dumps(dict(fit_seconds=fit_seconds, series_by_label=len(cells),
                              total_after_imports=time.monotonic()-started)))
        return
    old = json.loads((OLD / "dwell_results.json").read_text())
    audit_rows, rows, sym_directions, audit_cells, cells = [], [], [], {}, {}
    sources = list(historic())
    if args.stage == "full":
        sources.extend(new_cells())
    for key, source, files in sources:
        for index in LABELS:
            for row, draws in summarize(key, source, files, index, old):
                series = row["series"]
                cell_key = row["kernel"], series, row["label"]
                m = row["M"]
                if source == "round8":
                    audit_rows.append(row)
                    if m <= 80:
                        audit_cells.setdefault(cell_key, {})[m] = row, draws
                if source == "round8" and m not in CHAINS["recip"][0]:
                    continue
                if series not in SERIES:
                    sym_directions.append(row)
                    continue
                if row["kernel"] == "recip" and series == "asym21" and m > 40:
                    continue
                rows.append(row)
                cells.setdefault(cell_key, {})[m] = row, draws
    if args.stage == "z0":
        write_csv("z0_cells", audit_rows)
        write_csv("z0_ratios", list(ratio_rows(audit_cells, CHAINS)))
        print(f"Audited {len(audit_rows)} rows; historic counts, exposures and point estimates match.")
        return
    for kernel in CHAINS:
        for series in SERIES:
            selected = [r for r in rows if r["kernel"] == kernel and r["series"] == series]
            write_csv(f"{kernel}_{series}", sorted(selected, key=lambda r: (r["label"], r["M"])))
    write_csv("sym_directions", sorted(sym_directions,
                                      key=lambda r: (r["kernel"], r["label"], r["series"], r["M"])))
    ratios = sorted(ratio_rows(cells, CHAINS),
                    key=lambda r: (r["label"], r["series"], r["kernel"], r["M0"], r["kappa"]))
    write_csv("ratios", ratios)
    write_csv("z2_overlap", list(comparisons(ratios)))
    print(json.dumps(dict(aggregation_seconds=time.monotonic()-started, rows=len(rows))))


if __name__ == "__main__":
    main()
