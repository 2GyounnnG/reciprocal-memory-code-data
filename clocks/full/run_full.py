import datetime as dt
import json
import math
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
CONFIG_PATH = ROOT / "grid_config.json"
STATE_PATH = ROOT / "run_state.json"
LOG_PATH = ROOT / "budget.jsonl"
BINARY = Path("/private/var/folders/kn/mzh0njq57ksfymg670w78pww0000gn/T/opencode/two_clocks_full")
PILOT_PATHS_PER_CELL = 8
MAX_REPLICATES = 200
THREADS = 8
PER_THREAD_BUDGET = 180.0
CELL_WALL_BUDGET = 180.0
GLOBAL_WALL_BUDGET = 40 * 60.0
DEFAULT_BATCH_BUDGET = 150.0


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def cell_key(cell):
    return f"{cell['kernel']}_{cell['model']}_M{cell['M']}"


def cell_file(cell):
    return ROOT / "paths" / f"{cell_key(cell)}.jsonl"


def read_records(cell):
    path = cell_file(cell)
    if not path.exists():
        return []
    records = []
    with path.open() as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n")


def log_budget(row):
    with LOG_PATH.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_or_start_state(config):
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    state = {
        "started_utc": utc_now(),
        "started_epoch": time.time(),
        "global_wall_budget_seconds": config["global_wall_budget_seconds"],
        "per_thread_cell_budget_seconds": config["per_thread_cell_budget_seconds"],
        "threads_per_cell": config["threads_per_cell"],
        "cell_aggregate_budget_seconds": config["cell_aggregate_budget_seconds"],
        "cell_wall_budget_seconds": CELL_WALL_BUDGET,
        "global_stop": False,
        "cell_state": {},
    }
    write_state(state)
    return state


def get_cell_state(state, cell):
    return state["cell_state"].setdefault(cell_key(cell), {
        "status": "not_started",
        "cell_wall_used_seconds": 0.0,
        "pilot_target_replicates": PILOT_PATHS_PER_CELL,
    })


def pilot_records(records):
    return sorted(
        (row for row in records if row.get("role") == "pilot"),
        key=lambda row: row["rep"],
    )


def completed_records(records):
    return [row for row in records if row.get("completed")]


def calculate_target_n(state_for_cell, records):
    first_eight = pilot_records(records)[:PILOT_PATHS_PER_CELL]
    if len(first_eight) < PILOT_PATHS_PER_CELL:
        return None
    mean_path_wall = sum(float(row["path_wall_seconds"]) for row in first_eight) / len(first_eight)
    aggregate_budget = PER_THREAD_BUDGET * THREADS
    target = min(MAX_REPLICATES, math.floor(aggregate_budget / mean_path_wall))
    state_for_cell["pilot_mean_single_path_wall_seconds"] = mean_path_wall
    state_for_cell["cell_aggregate_budget_seconds"] = aggregate_budget
    state_for_cell["target_replicates"] = target
    state_for_cell["pilot_seed_min"] = min(row["seed"] for row in first_eight)
    state_for_cell["pilot_seed_max"] = max(row["seed"] for row in first_eight)
    state_for_cell["target_determined_utc"] = utc_now()
    return target


def choose_batch(cell_state, records, config):
    target = cell_state.get("target_replicates")
    all_done = completed_records(records)
    if target is not None:
        if len(records) >= target:
            cell_state["status"] = "completed"
            cell_state["completed_replicates"] = len(all_done)
            cell_state["attempted_replicates"] = len(records)
            return None
        role = "production"
        needed = target - len(records)
    else:
        pilot_attempts = pilot_records(records)
        if len(pilot_attempts) >= PILOT_PATHS_PER_CELL:
            target = calculate_target_n(cell_state, records)
            if target is not None:
                cell_state["status"] = "pilot_complete"
                return choose_batch(cell_state, records, config)
        role = "pilot"
        needed = PILOT_PATHS_PER_CELL - len(pilot_records(records))

    rep = max((int(row["rep"]) for row in records), default=-1) + 1
    return role, rep, needed


def next_ready_cell(config, state):
    for cell in config["cells"]:
        if cell["status"] != "ready":
            continue
        cell_state = get_cell_state(state, cell)
        if cell_state["status"] in ("completed", "cell_budget_exhausted"):
            continue
        records = read_records(cell)
        batch = choose_batch(cell_state, records, config)
        if batch is None:
            continue
        role, first_rep, needed = batch
        return cell, cell_state, records, role, first_rep, needed
    return None


def run_batch(cell, cell_state, records, role, first_rep, needed,
              batch_seconds, global_remaining):
    cell_remaining = CELL_WALL_BUDGET - cell_state["cell_wall_used_seconds"]
    allowance = min(batch_seconds, cell_remaining, global_remaining)
    if allowance <= 1.0:
        if cell_remaining <= 1.0:
            cell_state["status"] = "cell_budget_exhausted"
            cell_state["completed_replicates"] = len(completed_records(records))
            cell_state["attempted_replicates"] = len(records)
        return {"skipped": True, "cell_remaining": cell_remaining,
                "global_remaining": global_remaining}

    kind = ("global_limit" if global_remaining <= min(batch_seconds, cell_remaining)
            else "cell_limit" if cell_remaining <= batch_seconds
            else "runner_slice")
    wall_budget = max(0.1, allowance - 0.5)
    out_path = cell_file(cell)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(BINARY), str(out_path), cell["kernel"], cell["model"], str(cell["M"]),
        str(cell["H"]), str(cell["rep_seed_base"]), str(THREADS),
        str(first_rep), str(needed), f"{wall_budget:.6f}", role, kind,
    ]
    began = time.monotonic()
    started_utc = utc_now()
    process_error = ""
    stderr = ""
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=wall_budget + 2.0, check=False)
        stderr = result.stderr.strip()
        if result.returncode:
            process_error = f"returncode={result.returncode}"
    except subprocess.TimeoutExpired as exc:
        stderr = (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        process_error = "external_timeout"
    outer_wall = time.monotonic() - began
    timing = {}
    if stderr:
        try:
            timing = json.loads(stderr.splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            process_error = process_error or "unparsed_timing"
    charged_wall = float(timing.get("wall_seconds", outer_wall))
    cell_state["cell_wall_used_seconds"] += charged_wall
    if process_error:
        cell_state["process_error"] = process_error
    fresh_records = read_records(cell)
    batch_records = [row for row in fresh_records if int(row["rep"]) >= first_rep]
    valid_count = len(completed_records(fresh_records))
    cell_state["last_updated_utc"] = utc_now()
    cell_state["completed_replicates"] = valid_count
    cell_state["attempted_replicates"] = len(fresh_records)
    if cell_state.get("target_replicates") is not None:
        if len(fresh_records) >= cell_state["target_replicates"]:
            cell_state["status"] = "completed"
        elif cell_state["cell_wall_used_seconds"] >= CELL_WALL_BUDGET:
            cell_state["status"] = "cell_budget_exhausted"
        else:
            cell_state["status"] = "production_in_progress"
    elif len(pilot_records(fresh_records)) >= PILOT_PATHS_PER_CELL:
        cell_state["status"] = "pilot_complete"
    elif cell_state["cell_wall_used_seconds"] >= CELL_WALL_BUDGET:
        cell_state["status"] = "pilot_incomplete_cell_budget"
    else:
        cell_state["status"] = "pilot_in_progress"

    budget_row = {
        "started_utc": started_utc,
        "ended_utc": utc_now(),
        "cell": cell_key(cell),
        "role": role,
        "rep_first": first_rep,
        "requested_tasks": needed,
        "records_written_in_batch": len(batch_records),
        "wall_stop_kind": kind,
        "wall_budget_seconds": wall_budget,
        "outer_wall_seconds": outer_wall,
        "child_timing": timing,
        "process_error": process_error,
    }
    log_budget(budget_row)
    return budget_row


def main():
    batch_seconds = DEFAULT_BATCH_BUDGET
    if len(sys.argv) == 3 and sys.argv[1] == "--batch-seconds":
        batch_seconds = float(sys.argv[2])
    config = json.loads(CONFIG_PATH.read_text())
    state = load_or_start_state(config)
    state["threads_per_cell"] = THREADS
    state["cell_aggregate_budget_seconds"] = PER_THREAD_BUDGET * THREADS
    global_elapsed = time.time() - state["started_epoch"]
    global_remaining = GLOBAL_WALL_BUDGET - global_elapsed
    if global_remaining <= 0:
        state["global_stop"] = True
        state["global_stop_reason"] = "40-minute wall-clock budget reached"
        state["stopped_utc"] = utc_now()
        write_state(state)
        print(json.dumps({"status": "global_budget_exhausted",
                          "global_elapsed_seconds": global_elapsed}))
        return

    batch_start = time.monotonic()
    jobs = []
    while time.monotonic() - batch_start < batch_seconds:
        global_elapsed = time.time() - state["started_epoch"]
        global_remaining = GLOBAL_WALL_BUDGET - global_elapsed
        if global_remaining <= 1:
            state["global_stop"] = True
            state["global_stop_reason"] = "40-minute wall-clock budget reached"
            state["stopped_utc"] = utc_now()
            break
        selected = next_ready_cell(config, state)
        if selected is None:
            state["global_stop"] = True
            state["global_stop_reason"] = "all runnable cells complete or budget-exhausted"
            state["stopped_utc"] = utc_now()
            break
        cell, cell_state, records, role, first_rep, needed = selected
        if cell_state.get("target_replicates") is None and len(pilot_records(records)) >= PILOT_PATHS_PER_CELL:
            calculate_target_n(cell_state, records)
            state["cell_state"][cell_key(cell)] = cell_state
            write_state(state)
            selected = next_ready_cell(config, state)
            if selected is None:
                continue
            cell, cell_state, records, role, first_rep, needed = selected
        remaining_batch = batch_seconds - (time.monotonic() - batch_start)
        row = run_batch(cell, cell_state, records, role, first_rep, needed,
                        remaining_batch, global_remaining)
        jobs.append(row)
        state["last_cell"] = cell_key(cell)
        state["last_update_utc"] = utc_now()
        write_state(state)
        if row.get("skipped"):
            break

    state["global_elapsed_seconds"] = time.time() - state["started_epoch"]
    write_state(state)
    print(json.dumps({
        "jobs": len(jobs),
        "batch_elapsed_seconds": time.monotonic() - batch_start,
        "global_elapsed_seconds": state["global_elapsed_seconds"],
        "last_cell": state.get("last_cell"),
        "global_stop": state["global_stop"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
