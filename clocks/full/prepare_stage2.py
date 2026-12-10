import csv
import json
import math
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[3]
RELEASE = PROJECT / "work" / "release" / "windows"
OUT = Path(__file__).resolve().parent
PILOT_PATH = PROJECT / "work" / "clocks" / "pilot_paths.jsonl"
PILOT_SOURCE = PROJECT / "work" / "clocks" / "two_clocks.cpp"
MAX_RECIPROCAL_M = 56
MAX_EQUAL_M = 32
PILOT_H_FACTOR = 500
PILOT_H_FLOOR = 1000
HORIZON_MULTIPLIER = 30
THREADS = 8
PER_THREAD_BUDGET_SECONDS = 180
GLOBAL_BUDGET_SECONDS = 40 * 60


def read_table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def table_row(path, series, m):
    matches = [row for row in read_table(path)
               if row["series"] == series and row["label"] == "r25_w6"
               and int(row["M"]) == m]
    return matches[0] if matches else None


def finite_number(value):
    if value in ("", None):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def make_cell(kernel, model, m):
    series = "sym" if model == "sym" else "asym12"
    stationary_path = RELEASE / "stationary" / "tables" / f"{kernel}_{series}.csv"
    stationary = table_row(stationary_path, series, m)
    if stationary is None:
        return {
            "kernel": kernel, "model": model, "M": m,
            "status": "unavailable_no_stationary_summary",
            "reason": f"{stationary_path.relative_to(PROJECT)} has no primary-label row at M={m}",
        }

    stationary_tau = finite_number(stationary["tau"])
    prepared_path = RELEASE / "prepared" / "tables" / "prepared_stationary.csv"
    prepared_matches = [
        row for row in read_table(prepared_path)
        if row["kernel"] == kernel and row["series"] == series and int(row["M"]) == m
    ]
    prepared_tau = finite_number(prepared_matches[0]["prepared_direct_tau"]) if prepared_matches else None
    candidates = [value for value in (stationary_tau, prepared_tau) if value is not None]
    if not candidates:
        return {
            "kernel": kernel, "model": model, "M": m,
            "status": "unavailable_no_average_switch_time",
            "stationary_summary": str(stationary_path.relative_to(PROJECT)),
            "prepared_summary": str(prepared_path.relative_to(PROJECT)),
        }

    pilot_h = max(PILOT_H_FLOOR, PILOT_H_FACTOR * m)
    horizon = max(HORIZON_MULTIPLIER * max(candidates), pilot_h)
    base = 2_612_090_000 + (100_000_000 if kernel == "equal" else 0)
    base += (10_000_000 if model == "sym" else 0) + m * 1000
    return {
        "kernel": kernel,
        "model": model,
        "M": m,
        "status": "ready",
        "direction": "low_to_high",
        "stationary_label": "r25_w6",
        "stationary_mean_switch_time": stationary_tau,
        "stationary_source": str(stationary_path.relative_to(PROJECT)),
        "prepared_mean_switch_time": prepared_tau,
        "prepared_source": str(prepared_path.relative_to(PROJECT)) if prepared_tau is not None else None,
        "prepared_switch_definition": "prepared_direct_tau, source-core radius fraction 0.25",
        "H_source_mean_switch_time": max(candidates),
        "H": horizon,
        "pilot_floor_H": pilot_h,
        "H_factor": HORIZON_MULTIPLIER,
        "rep_seed_base": base,
    }


def main():
    stationary_grids = {}
    for kernel in ("recip", "equal"):
        maximum = MAX_RECIPROCAL_M if kernel == "recip" else MAX_EQUAL_M
        path = RELEASE / "stationary" / "tables" / f"{kernel}_sym.csv"
        stationary_grids[kernel] = sorted({
            int(row["M"]) for row in read_table(path)
            if row["label"] == "r25_w6" and int(row["M"]) <= maximum
        })

    cells = []
    for kernel in ("recip", "equal"):
        for m in stationary_grids[kernel]:
            for model in ("sym", "asym"):
                cells.append(make_cell(kernel, model, m))
    cells.sort(key=lambda cell: (cell["M"], 0 if cell["kernel"] == "equal" else 1,
                                0 if cell["model"] == "sym" else 1))

    pilot_sources = {
        "pilot_report": "work/clocks/PILOT_AZ.md",
        "pilot_simulator": str(PILOT_SOURCE.relative_to(PROJECT)),
        "pilot_data_sha256": __import__("hashlib").sha256(PILOT_PATH.read_bytes()).hexdigest(),
    }
    config = {
        "task": "TASK_AZ_stage2.md",
        "global_wall_budget_seconds": GLOBAL_BUDGET_SECONDS,
        "per_thread_cell_budget_seconds": PER_THREAD_BUDGET_SECONDS,
        "threads_per_cell": THREADS,
        "cell_aggregate_budget_seconds": THREADS * PER_THREAD_BUDGET_SECONDS,
        "pilot_replicates_per_cell": 8,
        "target_replicates_formula": "min(200, floor(cell_aggregate_budget_seconds / mean_wall_seconds_of_first_8))",
        "pilot_cutoff_floor": "max(1000,500*M)",
        "horizon_formula": "max(30*max(stationary_mean_switch_time, prepared_mean_switch_time_if_present), max(1000,500*M))",
        "stationary_mean_time_label": "r25_w6",
        "grid_from_symmetric_primary_summary": stationary_grids,
        "pilot_sources": pilot_sources,
        "cells": cells,
    }
    (OUT / "grid_config.json").write_text(json.dumps(config, indent=2) + "\n")
    with (OUT / "cell_plan.csv").open("w", newline="") as stream:
        fields = [
            "kernel", "model", "M", "status", "stationary_mean_switch_time",
            "prepared_mean_switch_time", "H_source_mean_switch_time", "H",
            "pilot_floor_H", "rep_seed_base", "reason",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for cell in cells:
            writer.writerow({field: cell.get(field, "") for field in fields})
    print(json.dumps({
        "cells": len(cells),
        "ready": sum(cell["status"] == "ready" for cell in cells),
        "unavailable": sum(cell["status"] != "ready" for cell in cells),
        "grid": stationary_grids,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
