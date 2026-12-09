"""Apply a hard wall-clock timeout and reap the entire child process group."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def run(command, limit):
    started = time.monotonic()
    start_utc = utc()
    timed_out = False
    child = subprocess.Popen(command, start_new_session=True)
    try:
        child.wait(timeout=max(0.001, limit - (time.monotonic() - started)))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        if group_exists(child.pid):
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=2)
            deadline = time.monotonic() + 2
            while group_exists(child.pid) and time.monotonic() < deadline:
                time.sleep(0.025)
    record = dict(command=command, limit_seconds=limit, start_utc=start_utc, end_utc=utc(),
                  wall_seconds=time.monotonic() - started, timed_out=timed_out, pid=child.pid,
                  group_gone=not group_exists(child.pid), returncode=child.returncode)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seconds", type=float)
    parser.add_argument("journal", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    record = run(args.command, args.seconds)
    with args.journal.open("a") as handle:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    print(json.dumps(record), flush=True)
    if not record["group_gone"]:
        sys.exit(125)
    if record["timed_out"]:
        sys.exit(124)
    sys.exit(record["returncode"])


if __name__ == "__main__":
    main()
