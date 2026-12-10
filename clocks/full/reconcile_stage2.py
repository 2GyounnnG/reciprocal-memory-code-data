import datetime as dt
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
THREADS = 8
PER_THREAD_BUDGET = 180
PILOT_COUNT = 8
MAX_REPLICATES = 200


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def read_paths(cell):
    path = ROOT / "paths" / f"{cell['kernel']}_{cell['model']}_M{cell['M']}.jsonl"
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    config = json.loads((ROOT / "grid_config.json").read_text())
    state = json.loads((ROOT / "run_state.json").read_text())
    budget_rows = [json.loads(line) for line in (ROOT / "budget.jsonl").read_text().splitlines()]
    corrections = []

    for cell in config["cells"]:
        if cell["status"] != "ready":
            continue
        key = f"{cell['kernel']}_{cell['model']}_M{cell['M']}"
        records = read_paths(cell)
        pilot_attempts = sorted(
            (record for record in records if record["role"] == "pilot"),
            key=lambda record: record["rep"],
        )
        if len(pilot_attempts) < PILOT_COUNT:
            continue

        first_eight = pilot_attempts[:PILOT_COUNT]
        mean_seconds = sum(float(row["path_wall_seconds"]) for row in first_eight) / PILOT_COUNT
        aggregate_budget = THREADS * PER_THREAD_BUDGET
        target = min(MAX_REPLICATES, math.floor(aggregate_budget / mean_seconds))
        cell_state = state["cell_state"][key]
        complete_pilot = sorted(
            (record for record in pilot_attempts if record.get("completed")),
            key=lambda record: record["rep"],
        )[:PILOT_COUNT]
        old_mean = (
            sum(float(row["path_wall_seconds"]) for row in complete_pilot) / len(complete_pilot)
            if len(complete_pilot) == PILOT_COUNT else None
        )
        old_target = (
            min(MAX_REPLICATES, math.floor(aggregate_budget / old_mean))
            if old_mean else None
        )
        first_pilot_batch = next((
            row for row in budget_rows
            if row["cell"] == key and row["role"] == "pilot" and row["rep_first"] == 0
        ), None)
        cell_state.update(
            pilot_mean_single_path_wall_seconds=mean_seconds,
            cell_aggregate_budget_seconds=aggregate_budget,
            target_replicates=target,
            pilot_seed_min=min(row["seed"] for row in first_eight),
            pilot_seed_max=max(row["seed"] for row in first_eight),
            target_determined_utc=(
                first_pilot_batch["ended_utc"] if first_pilot_batch
                else cell_state.get("target_determined_utc")
            ),
            pilot_c_rule="mean path wall of first 8 attempts, including interrupted attempts",
        )
        if old_mean != mean_seconds or old_target != target:
            corrections.append({
                "cell": key,
                "first_8_reps": [row["rep"] for row in first_eight],
                "old_selection": "first 8 fully completed pilot-tagged paths",
                "old_c": old_mean,
                "corrected_c": mean_seconds,
                "old_target_N": old_target,
                "corrected_target_N": target,
                "attempted_paths": len(records),
                "fully_observed_paths": sum(bool(row.get("completed")) for row in records),
                "extra_pilot_tagged_attempts_after_first_8": [
                    row["rep"] for row in pilot_attempts[PILOT_COUNT:]
                ],
                "cell_status": cell_state["status"],
            })

    state["budget_rule_reconciled_utc"] = utc_now()
    state["budget_rule_reconciliation"] = (
        "c and N use the first 8 attempts in rep order, counting wall-budget-interrupted "
        "attempts; this corrected the M=32 symmetric equal-window pilot selection."
    )
    (ROOT / "run_state.json").write_text(json.dumps(state, indent=2) + "\n")
    (ROOT / "reconciliation.json").write_text(json.dumps({
        "rule": "c is the average wall time of the first 8 attempts, including interrupted attempts",
        "aggregate_B_thread_seconds": THREADS * PER_THREAD_BUDGET,
        "corrections": corrections,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
