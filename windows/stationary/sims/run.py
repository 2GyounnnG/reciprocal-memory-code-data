"""Run seed-disjoint timed jobs and retain measured runtime and raw paths."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "nucleation" / "drift"))
from watchdog import run


def run_jobs(stage, jobs, limit):
    started = time.monotonic()
    for kernel, model, m, span, reps, timeout in jobs:
        name = f"{stage}_{kernel}_{model}_{m}.jsonl"
        if Path(name).exists():
            raise SystemExit(f"Output exists: {name}")
        left = limit-(time.monotonic()-started)
        if left < 3:
            raise SystemExit(f"{stage} block limit reached")
        seed = (1030000000 + 10000000*(stage == "data") +
                1000000*(kernel == "equal") + 100000*model + 1000*m)
        command = ["./finite", kernel, name, str(model), str(m), "20000",
                   str(span), str(reps), str(seed)]
        # Capture the binary's local timing, including the CPU used by all
        # worker threads. The watchdog independently measures total child wall.
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd) as stream:
            stdout = os.dup(1)
            try:
                sys.stdout.flush()
                os.dup2(write_fd, 1)
                result = run(command, min(timeout, left-2))
            finally:
                os.dup2(stdout, 1)
                os.close(stdout)
                os.close(write_fd)
            timing = stream.read().strip()
        result.update(stage=stage, kernel=kernel, model=model, M=m, span=span, reps=reps, seed=seed)
        if timing:
            result.update(sim=json.loads(timing))
        if result["returncode"] == 0:
            with Path(name).open() as stream:
                rows = [json.loads(line) for line in stream]
            counts = [sum(row["labels"][0]["switches"][k] for row in rows) for k in (0, 1)]
            exposures = [sum(sum(half[k] for half in row["labels"][0]["half_exposure"])
                             for row in rows) for k in (0, 1)]
            assert len(rows) == reps and rows[-1]["seed"] == seed+reps-1
            result.update(n=counts, S=exposures)
        with Path("budget.jsonl").open("a") as journal:
            journal.write(json.dumps(result)+"\n")
        print(json.dumps(result), flush=True)
        if result["timed_out"] or result["returncode"] or not result["group_gone"]:
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    run_jobs(plan["stage"], plan["jobs"], plan["limit"])


if __name__ == "__main__":
    main()
