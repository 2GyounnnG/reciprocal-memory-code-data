"""Parent-cluster intervals, A's release-field analyses and B's pulse curves."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import sqlite3
import time

import numpy as np
from numba import njit

from plan_ba import HERE, LIMITS, load_plan, read_json, utc, write_csv, write_json
from curve_fit import logistic

BOOTSTRAPS = 2000
SEEDS = {"A": 1_202_629_011, "B": 1_202_629_012}
ENDPOINTS = ("T10", "T100")


def quantiles(values):
    valid = np.isfinite(values)
    lo, hi = np.quantile(values[valid], (.025, .975)).tolist() if valid.any() else (None, None)
    return dict(lo95=lo, hi95=hi, bootstrap_valid=int(valid.sum()))


def ratio(numerator, denominator):
    out = np.full(np.shape(numerator), np.nan, dtype=float)
    return np.divide(numerator, denominator, out=out, where=np.asarray(denominator) > 0)


def proportion(counts, denominators):
    value = ratio(counts, denominators)
    return dict(hits=int(counts[0]), denominator=int(denominators[0]),
                proportion=float(value[0]), **quantiles(value[1:]))


def fit_curve(x, totals, counts):
    result = []
    for n, hits in zip(totals, counts):
        half, _ = logistic(x, hits, int(n)) if n else (np.nan, np.nan)
        result.append(half if x[0] <= half <= x[-1] else np.nan)
    return np.asarray(result)


@njit
def logit_terms(design, labels, multiplicity, beta, derivatives):
    hessian = np.zeros((3, 3))
    gradient = np.zeros(3)
    loss = 0.
    for i in range(len(labels)):
        n = multiplicity[i]
        if n == 0:
            continue
        x = design[i]
        z = beta[0] + beta[1]*x[1] + beta[2]*x[2]
        e = math.exp(-abs(z))
        y = labels[i]
        loss += n * (max(z, 0.) - y*z + math.log1p(e))
        if derivatives:
            residual = n * ((-e if y else 1.) if z >= 0 else (-1. if y else e))/(1+e)
            curvature = n * e / (1+e)**2
            for j in range(3):
                gradient[j] += x[j]*residual
                for k in range(3):
                    hessian[j, k] += x[j]*x[k]*curvature
    return loss, gradient, hessian


@njit
def fit_two(design, labels, multiplicity):
    beta = np.zeros(3)
    for _ in range(35):
        loss, gradient, hessian = logit_terms(design, labels, multiplicity, beta, True)
        if np.max(np.abs(gradient)) < 1e-7:
            return beta
        if abs(np.linalg.det(hessian)) < 1e-13:
            break
        step = np.linalg.solve(hessian, gradient)
        if np.max(np.abs(step)) < 1e-8:
            return beta
        for power in range(12):
            candidate = beta - step * 0.5**power
            new_loss, _, _ = logit_terms(design, labels, multiplicity, candidate, False)
            if new_loss <= loss + 8e-15 * (1 + loss):
                beta = candidate
                break
        if np.max(np.abs(beta)) > 200:
            break
    return np.full(3, np.nan)


def two_predictors(branches, multiplicity, label, age):
    x = np.column_stack((branches["phi_release"], branches["w"]))
    means, scale = x.mean(axis=0), x.std(axis=0)
    design = np.column_stack((np.ones(len(x)), (x-means)/scale))
    assert (scale > 0).all()
    fits = []
    for endpoint in ENDPOINTS:
        binary = branches[endpoint]
        if endpoint == "T100" and np.array_equal(branches["T10"], binary):
            draws = previous
        else:
            draws = np.array([fit_two(design, binary, weights)[1:]/scale
                              for weights in multiplicity])
        previous = draws
        for j, name in enumerate(("phi_release", "w")):
            fits.append(dict(target=label, t0=age, endpoint=endpoint, predictor=name,
                             coefficient=float(draws[0, j]) if np.isfinite(draws[0, j]) else None,
                             branches=len(x), successful_branches=int(binary.sum()),
                             **quantiles(draws[1:, j])))
    return fits


def bins(branches, parent_weights):
    rows = []
    phi = branches["phi_release"]
    ordered = np.argsort(phi, kind="stable")
    for i, box in enumerate(np.array_split(ordered, 5), 1):
        # Use an outcome-independent tie-break on the branch seed at a tied median share.
        tie = (branches["seed"][box]*2654435761) % 2**32
        sorted_by_w = box[np.lexsort((tie, branches["w"][box]))]
        low, high = np.array_split(sorted_by_w, 2)
        subsets = (low, high)
        for ep in ENDPOINTS:
            counts, denominators = [], []
            record = dict(bin=i, endpoint=ep, phi_min=float(phi[box].min()), phi_max=float(phi[box].max()),
                          low_phi_mean=float(phi[low].mean()), high_phi_mean=float(phi[high].mean()),
                          low_w_max=float(branches["w"][low].max()),
                          high_w_min=float(branches["w"][high].min()))
            for tag, group in zip(("low", "high"), subsets):
                weights = parent_weights[:, branches["parent_index"][group]]
                hit = weights @ branches[ep][group]
                n = weights.sum(axis=1)
                counts.append(hit)
                denominators.append(n)
                record.update({f"{tag}_{k}": v for k, v in proportion(hit, n).items()})
            diff = ratio(counts[1], denominators[1]) - ratio(counts[0], denominators[0])
            record.update(difference=float(diff[0]),
                          **{f"diff_{k}": v for k, v in quantiles(diff[1:]).items()})
            rows.append(record)
    return rows


def cell_data(db, cell, rng, offset):
    key = cell["id"]
    parents = np.array(db.execute("SELECT rep,seed,kept,last_check,phi_last FROM parents WHERE cell=? ORDER BY rep",
                                  (key,)).fetchall())
    n = cell["attempts"]
    np.testing.assert_array_equal(parents[:, 0], np.arange(n))
    np.testing.assert_array_equal(parents[:, 1], cell["seed_base"] + 300*np.arange(n))
    kept = parents[:, 2].astype(bool)
    np.testing.assert_array_equal(kept, (parents[:, 3] == cell["t0"]) & (abs(parents[:, 4]-cell["centre"]) <= 1))
    weights = np.vstack((np.ones(n, dtype=np.int64),
                         rng.multinomial(n, np.full(n, 1/n), size=BOOTSTRAPS)))
    knots = db.execute("SELECT arm,ell,w,target,v,a,phi_target FROM arms WHERE cell=? ORDER BY w", (key,)).fetchall()
    arms = defaultdict(list)
    branches = db.execute("""
        SELECT branches.arm,rep,branches.seed,phi_release,phi10,phi100,success10,success100,arms.w
        FROM branches JOIN arms USING(cell,arm) WHERE cell=? ORDER BY rep,branches.arm
    """, (key,)).fetchall()
    flags = np.zeros(n, dtype=bool)
    for arm, rep, seed, phi_release, phi10, phi100, s10, s100, w in branches:
        assert kept[rep] and int(parents[rep, 1])+arm == seed
        assert s10 == (cell["side"]*(phi10-cell["threshold"]) > 0)
        assert s100 == (cell["side"]*(phi100-cell["threshold"]) > 0)
        arms[arm].append((rep, seed, phi_release, w, s10, s100))
        flags[rep] = True
    assert np.array_equal(flags, kept)
    n_kept = int(kept.sum())
    assert len(branches) == len(knots)*n_kept
    totals = weights @ kept
    out, fit_groups, a_branches = [], defaultdict(list), defaultdict(list)
    dtype = [("parent_index", int), ("seed", np.int64), ("phi_release", float), ("w", float),
             ("T10", int), ("T100", int)]
    for arm, ell, w, target, v, a, phi_target in knots:
        data = np.array(arms[arm], dtype=dtype)
        np.testing.assert_array_equal(data["parent_index"], np.flatnonzero(kept))
        sample = data["phi_release"]
        p10, p50, p90 = np.quantile(sample, [.10, .50, .90])
        record = dict(cell=key, t0=cell["t0"], target=target, arm=arm, ell=ell, w=w, v=v, a=a,
                      phi_target=phi_target, release_n=n_kept, release_mean=float(sample.mean()),
                      release_sd=float(sample.std(ddof=1)), release_p10=float(p10),
                      release_p50=float(p50), release_p90=float(p90))
        draws = np.column_stack([weights[:, kept] @ data[ep] for ep in ENDPOINTS])
        for i, ep in enumerate(ENDPOINTS):
            out.append(dict(record, endpoint=ep, **proportion(draws[:, i], totals)))
        fit_groups[target].append((ell, w, draws))
        if cell["block"] == "A":
            data["parent_index"] += offset
            a_branches[target].append(data)
    return (out, fit_groups, a_branches, weights, totals,
            dict(cell=key, **proportion(totals, np.full_like(totals, n))))


def endpoints(cell, groups, totals, plan):
    result = []
    for target, group in groups.items():
        if cell["block"] == "A" and target in ("above_ju", "between_mc_j2"):
            continue
        ell, w = map(np.array, zip(*[(ell, w) for ell, w, _ in group]))
        values = np.stack([counts for _, _, counts in group], axis=1)
        for j, ep in enumerate(ENDPOINTS):
            counts = values[:, :, j]
            n = totals[0]
            mixed = int(np.count_nonzero((counts[0] > 0) & (counts[0] < n)))
            brackets = bool(counts[0].min() < n/2 < counts[0].max())
            if j and np.array_equal(values[:, :, 0], counts):
                raw = first
            else:
                raw = fit_curve(w if cell["block"] == "A" else np.log(ell), totals, counts)
            if not j:
                first = raw
            ell_50, w_50 = None, raw
            if cell["block"] == "B":
                assert mixed >= 5 and brackets
                ell_50 = np.exp(raw)
                w_50 = np.log1p(ell_50)/np.log1p(cell["t0"]+ell_50)
            else:
                root = next(r for r in plan["a_grid_convergence"] if r["t0"] == cell["t0"]
                            and r["target"] == target and r["step"] == .005)
            row = dict(cell=cell["id"], t0=cell["t0"], target=target, endpoint=ep, lengths=len(ell),
                       denominator_per_length=int(n), mixed_lengths=mixed, brackets_half=brackets,
                       w50=float(w_50[0]) if np.isfinite(w_50[0]) else None,
                       **{f"w50_{k}": v for k, v in quantiles(w_50[1:]).items()})
            if cell["block"] == "B":
                row.update(member=cell["member"], direction=cell["direction"], y=cell["y"],
                           ell50=float(ell_50[0]) if np.isfinite(ell_50[0]) else None,
                           **{f"ell50_{k}": v for k, v in quantiles(ell_50[1:]).items()})
            else:
                row.update(phi_target=root["phi_target"], deterministic_w_c=root["w_c"])
            result.append(row)
    return result


def compute_block(block, plan):
    rng = np.random.default_rng(SEEDS[block])
    curves, fits, retention, a_clusters, a_weights = [], [], [], [], []
    path = HERE / f"{block}_raw.sqlite"
    with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        sha = hashlib.sha256((HERE / "plan.json").read_bytes()).hexdigest()
        assert db.execute("SELECT value FROM provenance WHERE key='plan_sha256'").fetchone()[0] == sha
        cells = [json.loads(row[0]) for row in db.execute("SELECT spec FROM cells ORDER BY rowid")]
        refinements = {}
        for cell in cells:
            key = cell["id"]
            complete = db.execute("SELECT value FROM provenance WHERE key=?", (f"done:{key}",)).fetchone()
            assert complete, f"{key} has not completed"
            refinements[key] = json.loads(complete[0])
            offset = sum(array.shape[1] for array in a_weights)
            points, groups, branches, weights, totals, rate = cell_data(db, cell, rng, offset)
            curves.extend(points)
            fits.extend(endpoints(cell, groups, totals, plan))
            retention.append(rate)
            if block == "A":
                a_clusters.append((cell["t0"], branches))
                a_weights.append(weights)
        runs = [dict(start_utc=s, end_utc=e, wall_seconds=w, cpu_seconds=c)
                for s, e, w, c in db.execute("SELECT * FROM invocations ORDER BY start_utc")]
        stages = [dict(cell=key, kind=kind, wall_seconds=w, cpu_seconds=c)
                  for key, kind, w, c in db.execute(
                      "SELECT cell,kind,sum(wall_seconds),sum(cpu_seconds) FROM batches GROUP BY cell,kind")]
    save_csv(HERE / f"{block}_curves.csv", curves)
    save_csv(HERE / f"{block}_fits.csv", fits)
    if block == "A":
        weights = np.hstack(a_weights)
        everything = np.concatenate([array for _, groups in a_clusters for arms in groups.values() for array in arms])
        boxed = bins(everything, weights)
        coefficients = two_predictors(everything, weights[:, everything["parent_index"]], "all", None)
        for age, groups in a_clusters:
            for target, arms in groups.items():
                if target in ("above_ju", "between_mc_j2"):
                    continue
                stratum = np.concatenate(arms)
                coefficients.extend(two_predictors(stratum, weights[:, stratum["parent_index"]], target, age))
        save_csv(HERE / "A_release_bins.csv", boxed)
        save_csv(HERE / "A_release_logistic.csv", coefficients)
    return dict(retention=retention, runs=runs, stages=stages, refinements=refinements)


def save_csv(path, rows):
    if path.is_file():
        staged = path.with_suffix(".csv.pending")
        write_csv(staged, rows)
        staged.replace(path)
    else:
        write_csv(path, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=("A", "B"))
    args = parser.parse_args()
    plan = load_plan(args.block)
    start, stamp = time.perf_counter(), utc()
    out = HERE / f"{args.block}_stats.json"
    prior = read_json(out) if out.exists() else None
    path = HERE / f"{args.block}_raw.sqlite"
    with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as db:
        wall = db.execute("SELECT sum(wall_seconds) FROM invocations").fetchone()[0]
    if args.block == "A":
        fixed = (plan["budget"]["deterministic_seconds"]
                 + read_json(HERE / "C_s_neg_dense.json")["wall_seconds"]
                 + read_json(HERE / "C_s_neg_modes.json")["wall_seconds"])
        limit, planned_analysis = LIMITS["AC"], 60.
    else:
        fixed = plan["b_design_seconds"]
        limit, planned_analysis = LIMITS["B"], 30.
    remaining = limit - wall - fixed - 5.
    if prior:
        remaining -= prior["analysis_wall_seconds"]
    if remaining <= planned_analysis:
        raise SystemExit(f"{args.block} retains less than the analysis estimate ({planned_analysis:g}s)")
    import signal
    signal.alarm(math.floor(remaining))
    report = compute_block(args.block, plan)
    analysis_wall = time.perf_counter()-start
    executions = [] if not prior else prior.get("analysis_executions", [])
    executions.append(dict(start_utc=stamp, end_utc=utc(), wall_seconds=analysis_wall))
    report.update(analysis_executions=executions,
                  analysis_wall_seconds=sum(row["wall_seconds"] for row in executions),
                  bootstrap_draws=BOOTSTRAPS, bootstrap_seed=SEEDS[args.block])
    staged = out.with_suffix(".json.pending")
    write_json(staged, report)
    staged.replace(out)


if __name__ == "__main__":
    main()
