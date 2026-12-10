"""Deterministic Volterra calculations and design of the BA full grids."""

import csv
import functools
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from numba import njit
from scipy.optimize import brentq, minimize_scalar

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
WORK = PILOT.parent
RELEASE = WORK / "release"
DIRECTION = WORK / "direction" / "model_design_compact.json"
DIRECTION_V2 = WORK / "direction" / "v2" / "model_design_compact.json"
sys.path.insert(0, str(PILOT))
import pilot_ba as pilot
from deterministic_prediction import (
    AGES, BASELINE, HORIZON, J1, JU, J2, KM, KP, MC, STEPS, TARGETS, TOTAL,
    evaluate, length_for, product_weights, readout_lags, share, solve, utc,
)

A_ATTEMPTS = 180
B_ATTEMPTS = 192
A_OFFSETS = (-.06, -.035, -.018, -.01, -.006, -.003, 0, .003, .006, .01, .018, .035, .06)
B_OFFSETS = tuple(np.arange(-7, 8) * .00075) + (-.020, -.011, .011, .020)
LIMITS = {"AC": 900, "B": 2400}
B_REFINEMENT_ALLOWANCE = 10  # arms per cell reserved in the advance wall estimate
MODEL_KEYS = ("s_pos", "baseline", "s_neg_single", "s_neg")
DIRS = ("1_to_2", "2_to_1")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, record):
    with path.open("x") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@njit(inline="always")
def compact_bump(x, left, right):
    if left < x < right:
        u = (x - left) / (right - left)
        return math.exp(4 - 1 / (u * (1 - u)))
    return 0.0


@njit(inline="always")
def model_drift(phi, kind, amplitude, p, q):
    force = math.exp(math.tanh(phi))
    drift = KP * force - KM / force
    if kind == 1:
        drift += amplitude * (drift - phi) * math.exp(-0.5 * ((phi - p) / q)**2)
    elif kind == 2:
        drift += amplitude * (drift - phi) * compact_bump(phi, p, q)
    return drift


@njit
def shaped_solve(t0, ell, v, source, orientation, shape, lags, weights):
    """The pilot's explicit product-integration recurrence, extended to shaped f."""
    phi = np.empty(len(lags))
    feedback = np.empty_like(phi)
    kind, amplitude, p, q = shape
    for n in range(len(lags)):
        lag = lags[n]
        numerator = (v - source) * math.log1p(ell / (1 + lag))
        for k in range(n):
            numerator += weights[n, k] * feedback[k]
        if n:
            numerator += weights[n, n] * feedback[n - 1]
        phi[n] = source + numerator / math.log1p(t0 + ell + lag)
        feedback[n] = orientation * model_drift(orientation * phi[n], kind, amplitude, p, q) - source
    return phi


def mesh(horizon, step):
    logs = np.linspace(0, math.log1p(horizon), math.ceil(math.log1p(horizon) / step) + 1)
    times = np.expm1(logs)
    weights = product_weights(times)
    np.testing.assert_allclose(weights.sum(axis=1), logs, atol=2e-12, rtol=2e-12)
    for index in (10, len(times) // 2, len(times) - 1):
        np.testing.assert_allclose(weights[index] @ times,
                                   (1 + times[index]) * logs[index] - times[index], rtol=2e-12)
    return times, weights


def changes(fun, grid):
    samples = [float(fun(w)) for w in grid]
    crossings = []
    for a, b, fa, fb in zip(grid[:-1], grid[1:], samples[:-1], samples[1:]):
        if (fa > 0) != (fb > 0):
            crossings.append(dict(w=brentq(fun, a, b, xtol=2e-9),
                                  direction="up" if fb > 0 else "down",
                                  bracket=[float(a), float(b)]))
    return crossings


def first_up(items):
    return next(row["w"] for row in items if row["direction"] == "up")


def matched_thresholds(t0, target, times, weights):
    w_min = (target - J1) / (TOTAL - .02 - J1)
    grid = np.linspace(w_min, share(t0, .999*t0), 33)

    @functools.lru_cache(None)
    def row(w):
        return evaluate(t0, target, w, times, weights)

    return {key: changes(lambda w: row(w)[key] - cutoff, grid)
            for key, cutoff in (("phi_min", JU), ("phi10", MC), ("phi100", MC))}


def a_design():
    rows, controls, convergence = [], [], []
    targets = {"at_mc": MC}
    for step in STEPS:
        times, weights = mesh(HORIZON, step)
        if len(targets) == 1:
            t0 = AGES[-1]
            for label, anchor in (("mid_share", .815), ("high_share", .870)):
                def at_anchor(target):
                    return evaluate(t0, target, anchor, times, weights)["phi_min"] - JU
                targets[label] = round(brentq(at_anchor, JU+.12, MC, xtol=1e-7), 3)
        for t0 in AGES:
            for label, target in targets.items():
                crossings = matched_thresholds(t0, target, times, weights)
                critical = first_up(crossings["phi_min"])
                convergence.append(dict(t0=t0, target=label, phi_target=target, step=step,
                                        w_c=critical, crossings=crossings))
                if step != STEPS[-1]:
                    continue
                if label != "at_mc":
                    assert .78 <= critical <= .90
                for i, offset in enumerate(A_OFFSETS, 1):
                    row = evaluate(t0, target, critical + offset, times, weights)
                    rows.append(dict(t0=t0, target=label, phi_target=target, rank=i,
                                     w_c=critical, offset=offset, **row))
        if step == STEPS[-1]:
            with (PILOT / "deterministic_prediction.csv").open() as handle:
                for pilot_row in csv.DictReader(handle):
                    label = pilot_row["target"]
                    if label == "at_mc" or int(pilot_row["rank"]) not in (2, 4):
                        continue
                    t0 = int(pilot_row["t0"])
                    target = TARGETS[label]
                    row = evaluate(t0, target, float(pilot_row["w"]), times, weights)
                    controls.append(dict(t0=t0, target=label, phi_target=target,
                                         rank=int(pilot_row["rank"]), w_c=None, offset=None, **row))
                assert len(controls) == 8
    return rows + controls, convergence


def standard_thresholds(t0, source, orientation, mc, v, y, shape, times, weights):
    source, mc, v = orientation * source, orientation * mc, orientation * v
    start = max(.02, (orientation * JU - source) / (v - source) - .015)
    stop = min(share(t0, .999*t0), y + .08)
    grid = np.unique(np.r_[np.linspace(start, stop, 31), y, y-.01, y+.01])
    grid = grid[(grid >= start) & (grid <= stop)]

    @functools.lru_cache(None)
    def fields(w):
        length = length_for(t0, w)
        size = min(len(times), np.searchsorted(times, max(readout_lags(t0, length))) + 1)
        lags = times[:size]
        phi = shaped_solve(t0, length, v, source, orientation, shape, lags, weights[:size, :size])
        return np.interp(readout_lags(t0, length), lags, phi) - mc

    return [changes(lambda w: fields(w)[i], grid) for i in (0, 1)]


def endpoint(record, key):
    entry = record[key]
    return record[entry["same_outcomes_as"]] if "same_outcomes_as" in entry else entry


def c_design():
    fig_m = read_json(RELEASE / "figures" / "figure_numbers.json")
    archive = read_json(RELEASE / "nucleation" / "comparison" / "results.json")
    e3 = archive["blocks"]["E3"]
    singles = read_json(RELEASE / "nucleation" / "drift" / "single_minimum_results.json")
    archived_models = read_json(RELEASE / "nucleation" / "drift" / "model_design.json")["E3"]
    f2 = fig_m["fig2"]
    specs = []
    for t, ell50, w50 in zip(f2["ages"], f2["ell50"], f2["w50"]):
        age = int(t)
        records = archive["baseline"][str(age)]["endpoints"]
        m = endpoint(records, "mc10")
        assert m["ell50"]["value"] == ell50 and m["w50"]["value"] == w50
        specs.append(("fig2", age, "baseline", records, None))
    for key in MODEL_KEYS:
        if key == "baseline":
            records = archive["baseline"]["1000000"]["endpoints"]
        elif key == "s_neg_single":
            cell = next(row for row in singles["cells"] if row["t0"] == 1_000_000)
            records = cell["results"]["strict"]["endpoints"]
        else:
            records = e3["series"][key]["1000000"]["endpoints"]
        late = e3["endpoint_refinement"]["series"]["1000000"]["endpoints"] if key == "s_neg" else None
        assert abs(endpoint(records, "mc10")["w50"]["value"] - fig_m["fig3"][key]["w50_1e6"]) <= 5e-6
        if late is not None:
            assert abs(late["mc100"]["w50"]["value"] - fig_m["fig3"][key]["w50_1e6_later_readout"]) <= 5e-6
        specs.append(("fig3", 1_000_000, key, records, late))
    rows, convergence = [], []
    for step in STEPS:
        times, weights = mesh(max(t for _, t, *_ in specs), step)
        check_v, check_ell = BASELINE["f_mc"], 1000.0
        phi_a = solve(10_000, check_ell, check_v, J1+share(10_000, check_ell)*(check_v-J1),
                      times[:101], weights[:101, :101])
        phi_c = shaped_solve(10_000, check_ell, check_v, J1, 1, (0, 0., 0., 1.),
                             times[:101], weights[:101, :101])
        np.testing.assert_allclose(phi_a, phi_c, atol=2e-13, rtol=0)
        for figure, t0, key, records, late in specs:
            model = archived_models[key]
            shape = (1, model["s"], model["xc"], model["sigma_b"])
            crossings = standard_thresholds(t0, J1, 1, model["mc"], model["f_mc"], model["y"],
                                            shape, times, weights)
            for ep, points in zip(("mc10", "mc100"), crossings):
                w = first_up(points)
                ell = length_for(t0, w)
                convergence.append(dict(figure=figure, t0=t0, model=key, endpoint=ep, step=step,
                                        w_c=w, ell_c=ell, crossings=points))
                if step != STEPS[-1]:
                    continue
                observed = endpoint(late if late is not None and ep == "mc100" else records, ep)
                e50, w50 = observed["ell50"], observed["w50"]
                rows.append(dict(figure=figure, t0=t0, model=key, endpoint=ep, mc=model["mc"],
                                 v=model["f_mc"], y=model["y"], ell_c=ell, w_c=w,
                                 ell50=e50["value"], ell50_lo=e50["ci95"][0], ell50_hi=e50["ci95"][1],
                                 w50=w50["value"], w50_lo=w50["ci95"][0], w50_hi=w50["ci95"][1],
                                 w_c_minus_w50=w-w50["value"]))
    return rows, convergence


def compact_members(design):
    data = read_json(design)
    np.testing.assert_allclose(data["model"]["roots"], [J1, JU, J2], atol=1e-12, rtol=0)
    reverse = pilot.b_design()
    baseline = dict(name="baseline", epsilon=0., support=[0., 0.],
                    j1_to_j2=dict(mc=MC, y=BASELINE["y"]),
                    j2_to_j1=dict(mc=reverse["mc"], y=reverse["y"]))
    if design == DIRECTION_V2:
        records = [baseline] + data["right_supported_family"] + data["left_supported_mirror_family"]
    else:
        records = [baseline] + [r for r in data["right_supported_family"]
                                if r["name"] in {"right_1", "right_2", "right_3"}]
        assert len(records) == 4
    for record in records:
        if "mc_1to2" in record:
            stored = [dict(mc=record[f"mc_{key}"], y=record[f"y_{key}"]) for key in ("1to2", "2to1")]
        else:
            stored = [record[key] for key in ("j1_to_j2", "j2_to_j1")]
        for sign in (1, -1):
            source = J1 if sign == 1 else J2
            lo, hi = (JU, J2) if sign == 1 else (J1, JU)
            spec, = (spec for spec in stored if lo < spec["mc"] < hi)
            shape = (2, record["epsilon"], *record["support"])
            f = lambda x: float(model_drift(x, *shape))
            ratio = lambda x: (x-source) / (f(x)-source)
            x = np.linspace(lo, hi, 6001)
            r = np.array([ratio(p) for p in x])
            candidates = []
            for i in np.flatnonzero((r[1:-1] < r[2:]) & (r[1:-1] < r[:-2])) + 1:
                res = minimize_scalar(ratio, bounds=(x[i-1], x[i+1]), method="bounded")
                candidates.append((res.fun, res.x))
            y, mc = min(candidates)
            assert abs(y-spec["y"]) < 1e-9 and abs(mc-spec["mc"]) < 1e-5
            yield record, sign, source, spec, shape, f(spec["mc"])


def b_design(design):
    if design is None:
        return [], []
    t0 = AGES[-1]
    times, weights = mesh(t0, STEPS[-1])
    cells, checks = [], []
    for record, sign, source, spec, shape, v in compact_members(design):
        direction = DIRS[0 if sign == 1 else 1]
        key = f"{record['name']}_{direction}"
        mc, y = spec["mc"], spec["y"]
        crossings = standard_thresholds(t0, source, sign, mc, v, y, shape, times, weights)
        w10, w100 = map(first_up, crossings)
        twin_offset = w100 - w10
        ws = {w10 + float(offset) for offset in B_OFFSETS}
        if abs(twin_offset) > .003:
            ws.update(w100 + float(offset) for offset in B_OFFSETS if abs(offset) <= .003)
        total = float(pilot.base(mc)[1])
        arms = []
        for length in sorted({round(length_for(t0, w)) for w in ws}):
            arms.append(dict(ell=float(length), w=share(t0, length), v=v, a=total, target="standard"))
        cells.append(dict(id=key, block="B", t0=t0, attempts=B_ATTEMPTS, centre=source,
                          source_total=float(pilot.base(source)[1]), side=sign, threshold=mc,
                          shape=list(shape), member=record["name"], direction=direction, y=y, arms=arms))
        checks.append(dict(cell=key, w10=w10, w100=w100, crossings=crossings, y=y, mc=mc, velocity=v))
    return cells, checks


def estimates(cells, deterministic_seconds, *, b_reserve=B_REFINEMENT_ALLOWANCE):
    pilot_run = read_json(PILOT / "pilot_summary.json")
    rates = pilot_run["performance"]
    rows = []
    for cell in cells:
        t0 = cell["t0"]
        r = rates["A" if cell["side"] == 1 else "B_2to1"]
        span = sum(min(t0, 100 * arm["ell"]) for arm in cell["arms"])
        reserve = (b_reserve * t0 if cell["block"] == "B" else 0)
        parent_cpu = r["mean_parent_cpu_seconds"] * t0 / AGES[-1]
        arm_cpu = r["arm_cpu_seconds_per_simulated_time"]
        cores = r["effective_worker_cores"]
        work = cell["attempts"] * (parent_cpu + arm_cpu * span) / cores
        extra = cell["attempts"] * arm_cpu * reserve / cores
        rows.append(dict(cell=cell["id"], block=cell["block"], initial_arms=len(cell["arms"]),
                         initial_wall_seconds=work, refinement_reserve_seconds=extra))
    a = sum(row["initial_wall_seconds"] for row in rows if row["block"] == "A")
    b = sum(row["initial_wall_seconds"] + row["refinement_reserve_seconds"]
            for row in rows if row["block"] == "B")
    totals = dict(AC=deterministic_seconds + 1.2 * a + 60, B=1.15 * b + 60 if b else 0.)
    return dict(per_cell=rows, projected_seconds=totals, deterministic_seconds=deterministic_seconds,
                limits_seconds=LIMITS)


def main():
    started, start_utc = time.perf_counter(), utc()
    a_rows, a_convergence = a_design()
    c_rows, c_convergence = c_design()
    a_seconds = time.perf_counter() - started
    ay = next((path for path in (DIRECTION_V2, DIRECTION) if path.is_file()), None)
    b_cells, b_checks = b_design(ay)
    b_seconds = time.perf_counter() - started - a_seconds
    a_cells = []
    for t0 in AGES:
        arms = [dict(r, a=TOTAL) for r in a_rows if r["t0"] == t0]
        a_cells.append(dict(id=f"A_{t0}", block="A", t0=t0, attempts=A_ATTEMPTS, centre=J1,
                            source_total=BASELINE["a_j1"], side=1, threshold=MC,
                            shape=[0, 0., 0., 1.], arms=arms))
    for i, cell in enumerate(a_cells + b_cells):
        cell["seed_base"] = 1_202_612_000 + 100_000 * i
    budget = estimates(a_cells + b_cells, a_seconds)
    if b_cells:
        budget["projected_seconds"]["B"] += b_seconds
    plan = dict(start_utc=start_utc, end_utc=utc(), budget=budget, b_design_seconds=b_seconds,
                ay_source=ay.relative_to(WORK).as_posix() if ay else None,
                ay_sha256=hashlib.sha256(ay.read_bytes()).hexdigest() if ay else None,
                cells=a_cells + b_cells, a_grid_convergence=a_convergence,
                c_grid_convergence=c_convergence, b_deterministic_anchors=b_checks)
    write_csv(HERE / "A_design.csv", a_rows)
    write_csv(HERE / "C_thresholds.csv", c_rows)
    write_json(HERE / "plan.json", plan)
    print(json.dumps(dict(start=start_utc, end=plan["end_utc"], budget=budget["projected_seconds"],
                          b_cells=len(b_cells))), flush=True)
    if any(budget["projected_seconds"][k] > limit for k, limit in LIMITS.items()):
        raise SystemExit("Advance projection exceeds the author's wall budget")


def supplement_v2():
    started, stamp = time.perf_counter(), utc()
    old = read_json(HERE / "plan.json")
    assert old["ay_source"] == DIRECTION.relative_to(WORK).as_posix() and DIRECTION_V2.is_file()
    original = {cell["id"]: cell for cell in old["cells"] if cell["block"] == "B"}
    v2_cells, checks = b_design(DIRECTION_V2)
    same, add = [], []
    for new in v2_cells:
        key = new["id"]
        if key in original:
            prior = original[key]
            assert {k: v for k, v in prior.items() if k != "seed_base"} == new
            same.append(key)
        else:
            add.append(new)
    assert set(same) == set(original) and len(add) == 6
    next_seed = max(cell["seed_base"] for cell in old["cells"]) + 100_000
    for i, cell in enumerate(add):
        cell["seed_base"] = next_seed + 100_000*i
    all_b = list(original.values()) + add
    budget = estimates(all_b, 0., b_reserve=5)
    extra_seconds = time.perf_counter() - started
    fixed = old["b_design_seconds"] + extra_seconds
    budget["projected_seconds"]["B"] += fixed
    supplement = dict(start_utc=stamp, end_utc=utc(), b_design_seconds=fixed,
                      ay_source=DIRECTION_V2.relative_to(WORK).as_posix(),
                      ay_sha256=hashlib.sha256(DIRECTION_V2.read_bytes()).hexdigest(),
                      reused_cells=same, cells=add, b_deterministic_anchors=checks, budget=budget)
    write_json(HERE / "plan_v2_B.json", supplement)
    print(json.dumps(dict(budget=budget["projected_seconds"]["B"], reused=len(same), added=len(add))),
          flush=True)
    if budget["projected_seconds"]["B"] > LIMITS["B"]:
        raise SystemExit("Advance projection exceeds the owner's wall budget")


def load_plan(block):
    plan = read_json(HERE / "plan.json")
    extension = HERE / "plan_v2_B.json"
    if block != "B" or not extension.is_file():
        return plan
    extra = read_json(extension)
    plan["b_v2"] = extra["ay_sha256"]
    plan["cells"] += extra["cells"]
    plan["budget"]["projected_seconds"]["B"] = extra["budget"]["projected_seconds"]["B"]
    plan["budget"]["per_cell"] = ([r for r in plan["budget"]["per_cell"] if r["block"] == "A"]
                                   + extra["budget"]["per_cell"])
    plan["b_design_seconds"] = extra["b_design_seconds"]
    return plan


if __name__ == "__main__":
    if sys.argv[1:] == ["--supplement-v2"]:
        supplement_v2()
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("Usage: plan_ba.py [--supplement-v2]")
