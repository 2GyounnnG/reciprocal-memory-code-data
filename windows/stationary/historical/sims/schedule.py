"""Run explicit JSON job plans and record timeout, CPU, and wall time per job."""
import argparse
import json
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/"nucleation"/"drift"))
from watchdog import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan')
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    started = time.monotonic()
    for job in plan['jobs']:
        left = plan['limit'] - (time.monotonic()-started)
        if left < 3:
            raise SystemExit('Block budget reached')
        command = job['command']
        if command[0] in ('./finite', './nucleation') and Path(command[2]).exists():
            raise SystemExit(f'Output exists: {command[2]}')
        processed = run(command, min(job['limit'], left-2))
        with Path('budget.jsonl').open('a') as journal:
            journal.write(json.dumps(processed)+'\n')
        print(json.dumps(processed), flush=True)
        if processed['timed_out'] or processed['returncode'] or not processed['group_gone']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
