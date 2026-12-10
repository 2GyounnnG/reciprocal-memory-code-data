"""Resume authorized full KMC from committed parent and branch records."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import signal
import sqlite3
import time
from types import FunctionType

import numpy as np
from numba import njit, typeof

from plan_ba import HERE, PILOT, KP, KM, LIMITS, compact_bump, length_for, load_plan, pilot, read_json, share, utc

import nucleation as released

WORKERS = 12
SEED_STRIDE = 300
RADIUS = released.RADIUS
STOP_REQUESTED = False


def stop_after_batch(*_):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def checkpoint_due(deadline):
    return STOP_REQUESTED or time.monotonic() >= deadline


@njit(inline="always")
def compact_feedback(phi, parameters):
    amplitude, left, right, _ = parameters
    force = math.exp(math.tanh(phi))
    forward, backward = KP * force, KM / force
    drift = forward - backward
    drift += amplitude * (drift - phi) * compact_bump(phi, left, right)
    total = forward + backward
    return (total + drift) / 2, total


def released_with(dispatcher, **replacements):
    """Bind the archived Python function body to a different feedback dispatcher."""
    fn = dispatcher.py_func
    rebound = FunctionType(fn.__code__, fn.__globals__ | replacements, fn.__name__)
    return njit(**{k: v for k, v in dispatcher.targetoptions.items() if k != "nopython"})(rebound)


def engines(kernel):
    natural = released_with(released.natural, _feedback=compact_feedback)
    standard = (released.parent_path, released.pulse_path, released.parameters_for(pilot.BASELINE))
    shaped = (released_with(released.parent_path, natural=natural),
              released_with(released.pulse_path, natural=natural),
              np.array([.2, .1, 1.2, pilot.BASELINE["thinning_bound"]]))
    for parent, pulse, parameters in (standard, shaped):
        parent.compile(tuple(map(typeof, (1, 100., *kernel, parameters, pilot.J1, 3.))))
        pulse.compile(tuple(map(typeof, (2, np.zeros_like(kernel[1]), 100., 10., *kernel,
                                         parameters, 1., 3.))))
    released.memory.compile(tuple(map(typeof, (np.zeros_like(kernel[1]), 100., kernel[-1]))))
    return standard, shaped


def prepare_db(connection, plan, block, *, plan_path=HERE / "plan.json"):
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS provenance (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS cells (id TEXT PRIMARY KEY, spec TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS arms (
            cell TEXT NOT NULL, arm INTEGER NOT NULL, ell REAL NOT NULL, w REAL NOT NULL,
            target TEXT NOT NULL, v REAL NOT NULL, a REAL NOT NULL, phi_target REAL,
            PRIMARY KEY(cell,arm)
        );
        CREATE TABLE IF NOT EXISTS parents (
            cell TEXT NOT NULL, rep INTEGER NOT NULL, seed INTEGER NOT NULL UNIQUE,
            kept INTEGER NOT NULL, phi_mid REAL NOT NULL, phi_last REAL NOT NULL,
            last_check REAL NOT NULL, frozen_points INTEGER NOT NULL, proposals INTEGER NOT NULL,
            accepted INTEGER NOT NULL, cpu_seconds REAL NOT NULL, state BLOB,
            PRIMARY KEY(cell,rep)
        );
        CREATE TABLE IF NOT EXISTS branches (
            cell TEXT NOT NULL, rep INTEGER NOT NULL, arm INTEGER NOT NULL, seed INTEGER NOT NULL UNIQUE,
            phi_release REAL NOT NULL, phi10 REAL NOT NULL, phi100 REAL NOT NULL,
            success10 INTEGER NOT NULL, success100 INTEGER NOT NULL, frozen_points INTEGER NOT NULL,
            proposals INTEGER NOT NULL, accepted INTEGER NOT NULL, cpu_seconds REAL NOT NULL,
            PRIMARY KEY(cell,rep,arm)
        );
        CREATE TABLE IF NOT EXISTS batches (
            id INTEGER PRIMARY KEY, cell TEXT NOT NULL, kind TEXT NOT NULL, start_utc TEXT NOT NULL,
            end_utc TEXT NOT NULL, wall_seconds REAL NOT NULL, cpu_seconds REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS invocations (
            start_utc TEXT PRIMARY KEY, end_utc TEXT NOT NULL, wall_seconds REAL NOT NULL,
            cpu_seconds REAL NOT NULL
        );
    """)
    digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    with connection:
        connection.execute("INSERT OR IGNORE INTO provenance VALUES ('plan_sha256',?)", (digest,))
        assert connection.execute("SELECT value FROM provenance WHERE key='plan_sha256'").fetchone()[0] == digest
        extension = HERE / "plan_v2_B.json"
        if block == "B" and extension.is_file() and "b_v2" in plan:
            digest = hashlib.sha256(extension.read_bytes()).hexdigest()
            connection.execute("INSERT OR IGNORE INTO provenance VALUES ('plan_v2_B_sha256',?)", (digest,))
            assert connection.execute(
                "SELECT value FROM provenance WHERE key='plan_v2_B_sha256'",
            ).fetchone()[0] == digest
        for cell in plan["cells"]:
            if cell["block"] != block:
                continue
            spec = {k: v for k, v in cell.items() if k != "arms"}
            inserted = connection.execute("INSERT OR IGNORE INTO cells VALUES (?,?)",
                                          (spec["id"], json.dumps(spec))).rowcount
            if inserted:
                insert_arms(connection, cell["id"], cell["arms"])


def insert_arms(connection, cell, arms):
    last = connection.execute("SELECT coalesce(max(arm),0) FROM arms WHERE cell=?", (cell,)).fetchone()[0]
    if last + len(arms) >= SEED_STRIDE:
        raise ValueError("Arm indices would overlap parent seed ranges")
    connection.executemany("INSERT INTO arms VALUES (?,?,?,?,?,?,?,?)",
                           [(cell, j, a["ell"], a["w"], a["target"], a["v"], a["a"], a.get("phi_target"))
                            for j, a in enumerate(arms, last + 1)])


def run_parent(cell, rep, kernel, parent_path, parameters):
    start = time.thread_time()
    t0 = float(cell["t0"])
    seed = cell["seed_base"] + SEED_STRIDE * rep
    state, frozen, proposals, accepted, kept, initial, reached = parent_path(
        seed, t0, *kernel, parameters, cell["centre"], cell["source_total"],
    )
    final = released.memory(state, reached, kernel[-1])
    assert bool(kept) == (reached == t0 and abs(final-cell["centre"]) <= RADIUS)
    return (cell["id"], rep, seed, int(kept), initial, final, reached, frozen, proposals, accepted,
            time.thread_time() - start, state.tobytes() if kept else None)


def run_branches(cell, parent, arms, kernel, pulse_path, parameters):
    rep, seed, blob = parent
    state = np.frombuffer(blob, dtype=np.float64).copy()
    t0, side, cutoff = float(cell["t0"]), cell["side"], cell["threshold"]
    rows = []
    for arm, ell, v, a in arms:
        start = time.thread_time()
        arm_seed = seed + arm
        release, phi10, phi100, frozen, proposals, accepted = pulse_path(
            arm_seed, state, t0, ell, *kernel, parameters, v, a,
        )
        assert all(map(math.isfinite, (release, phi10, phi100)))
        if min(t0, 10*ell) == min(t0, 100*ell):
            assert phi10 == phi100
        rows.append((cell["id"], rep, arm, arm_seed, release, phi10, phi100,
                     int(side*(phi10-cutoff) > 0), int(side*(phi100-cutoff) > 0),
                     frozen, proposals, accepted, time.thread_time()-start))
    return rows


def record_batch(connection, cell, kind, work, writer):
    start, cpu, stamp = time.perf_counter(), time.process_time(), utc()
    rows = work()
    with connection:
        writer(rows)
        connection.execute("INSERT INTO batches VALUES (NULL,?,?,?,?,?,?)",
                           (cell, kind, stamp, utc(), time.perf_counter()-start, time.process_time()-cpu))


def work_cell(connection, cell, pool, kernel, engine, deadline):
    key = cell["id"]
    parent_path, pulse_path, parameters = engine
    existing = {row[0] for row in connection.execute("SELECT rep FROM parents WHERE cell=?", (key,))}
    reps = [rep for rep in range(cell["attempts"]) if rep not in existing]
    for i in range(0, len(reps), WORKERS):
        if checkpoint_due(deadline):
            return False
        group = reps[i:i+WORKERS]
        record_batch(connection, key, "parent", lambda: list(pool.map(
            lambda rep: run_parent(cell, rep, kernel, parent_path, parameters), group,
        )), lambda rows: connection.executemany("INSERT INTO parents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows))
    arms = connection.execute("SELECT arm,ell,v,a FROM arms WHERE cell=? ORDER BY arm", (key,)).fetchall()
    done = set(connection.execute("SELECT rep,arm FROM branches WHERE cell=?", (key,)))
    kept = connection.execute("SELECT rep,seed,state FROM parents WHERE cell=? AND kept=1 ORDER BY rep",
                              (key,)).fetchall()
    jobs = [(parent, [arm for arm in arms if (parent[0], arm[0]) not in done]) for parent in kept]
    jobs = [job for job in jobs if job[1]]
    for i in range(0, len(jobs), WORKERS):
        if checkpoint_due(deadline):
            return False
        group = jobs[i:i+WORKERS]
        record_batch(connection, key, "branch", lambda: list(pool.map(
            lambda pair: run_branches(cell, *pair, kernel, pulse_path, parameters), group,
        )), lambda rows: connection.executemany(
            "INSERT INTO branches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (row for parent_rows in rows for row in parent_rows),
        ))
    return True


def refinements(connection, cell):
    grid = np.array(connection.execute("""
        SELECT arms.ell,arms.w,sum(success10),sum(success100),count(*)
        FROM arms JOIN branches USING(cell,arm) WHERE cell=? GROUP BY arm ORDER BY ell
    """, (cell["id"],)).fetchall())
    assert len(grid)
    length, w, hit10, hit100, count = grid.T
    assert np.all(count == count[0])
    n = count[0]
    needs = {(tuple(hits)): hits for hits in (hit10, hit100)
             if np.count_nonzero((hits > 0) & (hits < n)) < 5 or not (hits.min() < n/2 < hits.max())}
    if not needs:
        return []
    lengths = set()
    for hits in needs.values():
        if hits.min() >= n/2:
            suggestions = w[0] - np.array([.002, .004, .008, .013])
        elif hits.max() <= n/2:
            suggestions = w[-1] + np.array([.002, .004, .008, .013])
        else:
            center = int(np.argmin(abs(hits - n/2)))
            mixed = np.flatnonzero((hits > 0) & (hits < n))
            lo = max(0, min(mixed[0] if len(mixed) else center, center)-1)
            hi = min(len(w)-1, max(mixed[-1] if len(mixed) else center, center)+1)
            suggestions = (w[lo:hi]+w[lo+1:hi+1])/2
            if len(suggestions) < 6:
                subdivide = np.linspace(w[lo], w[hi], 11)[1:-1]
                suggestions = np.r_[suggestions, subdivide]
        viable = sorted({round(length_for(cell["t0"], x)) for x in suggestions
                         if 0 < x < share(cell["t0"], .999*cell["t0"])} - set(length))
        if not viable:
            raise RuntimeError(f"{cell['id']} transition refinement exhausted feasible lengths")
        lengths.update(viable)
    v, a = connection.execute("SELECT v,a FROM arms WHERE cell=? LIMIT 1", (cell["id"],)).fetchone()
    return [dict(ell=float(ell), w=share(cell["t0"], ell), target="standard", v=v, a=a)
            for ell in sorted(lengths)]


def forecast(connection, block, plan, new_arms=()):
    elapsed = connection.execute("SELECT coalesce(sum(wall_seconds),0) FROM batches").fetchone()[0]
    estimates = {r["cell"]: r for r in plan["budget"]["per_cell"]}
    rates = read_json(PILOT / "pilot_summary.json")["performance"]
    remaining = 0.
    for cell_json, in connection.execute("SELECT spec FROM cells"):
        cell = json.loads(cell_json)
        key, t0 = cell["id"], cell["t0"]
        if connection.execute("SELECT value FROM provenance WHERE key=?", (f"done:{key}",)).fetchone():
            continue
        rate = rates["A" if cell["side"] == 1 else "B_2to1"]
        n_parent, n_keep = connection.execute(
            "SELECT count(*),coalesce(sum(kept),0) FROM parents WHERE cell=?", (key,),
        ).fetchone()
        left = cell["attempts"] - n_parent
        remaining += left * rate["mean_parent_cpu_seconds"] * t0/1e6 / rate["effective_worker_cores"]
        for arm, ell in connection.execute("SELECT arm,ell FROM arms WHERE cell=?", (key,)):
            n_branch = connection.execute("SELECT count(*) FROM branches WHERE cell=? AND arm=?",
                                          (key, arm)).fetchone()[0]
            remaining += ((left+n_keep-n_branch) * min(t0,100*ell)
                          * rate["arm_cpu_seconds_per_simulated_time"] / rate["effective_worker_cores"])
        if block == "B" and left:
            remaining += estimates[key]["refinement_reserve_seconds"]
    remaining += sum(new_arms)
    if block == "A":
        fixed = plan["budget"]["deterministic_seconds"]
        dense_check = HERE / "C_s_neg_dense.json"
        if dense_check.is_file():
            fixed += read_json(dense_check)["wall_seconds"]
    else:
        fixed = plan["b_design_seconds"]
    limit = LIMITS["AC" if block == "A" else "B"]
    # Account for observed B kernel/scheduling cost if it exceeds the advance multiplier.
    factor = (1.20 if block == "A" else 1.15)
    measured = connection.execute("""
        SELECT b.cell,sum(b.wall_seconds),p.value FROM batches b
        JOIN provenance p ON p.key='done:' || b.cell WHERE b.kind IN ('parent','branch') GROUP BY b.cell
    """).fetchall()
    if measured:
        model = sum(estimates[key]["initial_wall_seconds"] + json.loads(value).get("refine_estimate", 0.)
                    for key, _, value in measured)
        factor = max(factor, sum(seconds for _, seconds, _ in measured) / model)
    projected = fixed + elapsed + factor*remaining + (60 if block == "A" else 30)
    if projected > limit:
        raise RuntimeError(f"{block} estimates {projected:.1f}s against {limit}s; stopped with raw rows committed")
    return limit - fixed - elapsed, projected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=("A", "B"))
    parser.add_argument("--slice-seconds", type=float, default=165.)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop_after_batch)
    signal.signal(signal.SIGINT, stop_after_batch)
    block = args.block
    opened, cpu_opened, stamp = time.monotonic(), time.process_time(), utc()
    plan = load_plan(block)
    budget_key = "AC" if block == "A" else "B"
    if plan["budget"]["projected_seconds"][budget_key] > LIMITS[budget_key]:
        raise SystemExit("Advance projection exceeds the owner's wall limit")
    if not any(cell["block"] == block for cell in plan["cells"]):
        raise SystemExit(f"No {block} cells in plan")
    path = HERE / f"{block}_raw.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=ON")
        prepare_db(db, plan, block)
        budget, projected = forecast(db, block, plan)
        signal.alarm(max(1, math.floor(budget)))
        checkpoint_reserve = 70. if block == "A" else 15.
        deadline = opened + min(args.slice_seconds, budget-checkpoint_reserve)
        decay, weights, mass = pilot.load_kernel(1)
        assert len(decay) == len(weights) == 32
        kernel = decay, weights, pilot.decay_table(decay), mass
        engine = engines(kernel)
        with db:
            db.execute("INSERT INTO batches VALUES (NULL,?,?,?,?,?,?)",
                       ("-", "setup", stamp, utc(), time.monotonic()-opened, time.process_time()-cpu_opened))
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            while True:
                if block == "B" and "b_v2" not in plan and (HERE / "plan_v2_B.json").is_file():
                    plan = load_plan(block)
                    if plan["budget"]["projected_seconds"]["B"] > LIMITS["B"]:
                        raise SystemExit("v2 projection exceeds the owner's wall limit")
                    prepare_db(db, plan, block)
                    _, projected = forecast(db, block, plan)
                next_cell = db.execute("""
                    SELECT spec FROM cells WHERE 'done:' || id NOT IN (SELECT key FROM provenance)
                    ORDER BY rowid LIMIT 1
                """).fetchone()
                if next_cell is None:
                    break
                cell = json.loads(next_cell[0])
                key = cell["id"]
                print(f"{utc()} {key} estimated {projected:.1f}s through {block}", flush=True)
                active = engine[0] if cell["shape"][1] == 0 else (
                    *engine[1][:2], np.array([*cell["shape"][1:], pilot.BASELINE["thinning_bound"]]),
                )
                while work_cell(db, cell, pool, kernel, active, deadline):
                    more = refinements(db, cell) if block == "B" else []
                    if not more:
                        base_count = next(len(spec["arms"]) for spec in plan["cells"] if spec["id"] == key)
                        extra_count = db.execute("SELECT count(*) FROM arms WHERE cell=?", (key,)).fetchone()[0] - base_count
                        rate = read_json(PILOT / "pilot_summary.json")["performance"][
                            "A" if cell["side"] == 1 else "B_2to1"]
                        arm_cost = (cell["attempts"] * cell["t0"] * rate["arm_cpu_seconds_per_simulated_time"]
                                    / rate["effective_worker_cores"])
                        with db:
                            db.execute("INSERT INTO provenance VALUES (?,?)",
                                       (f"done:{key}", json.dumps(dict(end_utc=utc(), extra_arms=extra_count,
                                                                    refine_estimate=arm_cost*extra_count))))
                        print(f"{utc()} {key} committed", flush=True)
                        _, projected = forecast(db, block, plan)
                        break
                    rate = read_json(PILOT / "pilot_summary.json")["performance"][
                        "A" if cell["side"] == 1 else "B_2to1"]
                    extra_cost = (len(more) * cell["attempts"] * cell["t0"]
                                  * rate["arm_cpu_seconds_per_simulated_time"]/rate["effective_worker_cores"])
                    _, projected = forecast(db, block, plan, (extra_cost,))
                    with db:
                        insert_arms(db, key, more)
                    print(f"{utc()} {key} added {len(more)} transition lengths", flush=True)
                else:
                    with db:
                        db.execute("INSERT INTO invocations VALUES (?,?,?,?)",
                                   (stamp, utc(), time.monotonic()-opened, time.process_time()-cpu_opened))
                    print(f"{utc()} {block} checkpointed; more work remains", flush=True)
                    return
        with db:
            db.execute("INSERT INTO invocations VALUES (?,?,?,?)",
                       (stamp, utc(), time.monotonic()-opened, time.process_time()-cpu_opened))
    signal.alarm(0)
    print(f"{utc()} {block} complete", flush=True)


if __name__ == "__main__":
    main()
