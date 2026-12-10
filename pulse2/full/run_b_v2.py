"""Run the complete AY v2 grid against its own 45-minute KMC clock."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import signal
import sqlite3
import time

import numpy as np

import run_full as kmc
from plan_ba import DIRECTION_V2, HERE, WORK, b_design, estimates, utc, write_json

WALL_LIMIT = 45 * 60
PLAN = HERE / "B_v2_plan.json"
RAW = HERE / "B_v2_raw.sqlite"


def main():
    started, stamp = time.monotonic(), utc()
    cpu_start = time.process_time()
    if RAW.exists() or PLAN.exists():
        raise FileExistsError("The AY v2 plan or database already exists")
    digest = hashlib.sha256(DIRECTION_V2.read_bytes()).hexdigest()
    cells, anchors = b_design(DIRECTION_V2)
    assert len(cells) == 14
    assert {c["member"] for c in cells} == {
        "baseline", "right_1", "right_2", "right_3", "right_4", "left_1", "left_2",
    }
    for i, cell in enumerate(cells):
        cell["seed_base"] = 1_203_612_000 + 100_000*i
    budget = estimates(cells, 0., b_reserve=5)
    budget["projected_seconds"]["B"] += time.monotonic()-started
    plan = dict(start_utc=stamp, wall_limit_seconds=WALL_LIMIT, cells=cells,
                ay_source=DIRECTION_V2.relative_to(WORK).as_posix(), ay_sha256=digest,
                deterministic_anchors=anchors, advance_estimate=budget)
    write_json(PLAN, plan)
    deadline = started + WALL_LIMIT
    print(f"{utc()} AY v2: {len(cells)} cells; projected {budget['projected_seconds']['B']:.1f}s", flush=True)
    # SIGALRM supplies the hard cutoff even if a worker is still inside a batch.
    # SQLite commits every batch separately, so an interrupted transaction rolls back.
    signal.signal(signal.SIGTERM, kmc.stop_after_batch)
    signal.setitimer(signal.ITIMER_REAL, max(.001, deadline-time.monotonic()))
    outcome = "complete"
    with sqlite3.connect(RAW) as db:
        kmc.prepare_db(db, plan, "B", plan_path=PLAN)
        decay, weights, mass = kmc.pilot.load_kernel(1)
        assert len(decay) == len(weights) == 32
        kernel = decay, weights, kmc.pilot.decay_table(decay), mass
        engines = kmc.engines(kernel)
        with db:
            db.execute("INSERT INTO provenance VALUES (?,?)", ("ay_sha256", digest))
            db.execute("INSERT INTO batches VALUES (NULL,?,?,?,?,?,?)",
                       ("-", "setup", stamp, utc(), time.monotonic()-started, time.process_time()-cpu_start))
        with ThreadPoolExecutor(max_workers=kmc.WORKERS) as pool:
            for cell in cells:
                key = cell["id"]
                if time.monotonic() >= deadline or kmc.STOP_REQUESTED:
                    outcome = "checkpoint"
                    break
                print(f"{utc()} {key} started", flush=True)
                active = engines[0] if cell["shape"][1] == 0 else (
                    *engines[1][:2], np.array([*cell["shape"][1:], kmc.pilot.BASELINE["thinning_bound"]]),
                )
                while kmc.work_cell(db, cell, pool, kernel, active, deadline):
                    more = kmc.refinements(db, cell)
                    if not more:
                        count = db.execute("SELECT count(*) FROM arms WHERE cell=?", (key,)).fetchone()[0]
                        with db:
                            db.execute("INSERT INTO provenance VALUES (?,?)",
                                       (f"done:{key}", json.dumps(dict(end_utc=utc(),
                                                                     extra_arms=count-len(cell["arms"])))))
                        print(f"{utc()} {key} complete ({count} lengths)", flush=True)
                        break
                    with db:
                        kmc.insert_arms(db, key, more)
                    print(f"{utc()} {key} added {len(more)} transition lengths", flush=True)
                else:
                    outcome = "checkpoint"
                    break
        with db:
            db.execute("INSERT INTO invocations VALUES (?,?,?,?)",
                       (stamp, utc(), time.monotonic()-started, time.process_time()-cpu_start))
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(f"{utc()} AY v2 {outcome} after {time.monotonic()-started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
