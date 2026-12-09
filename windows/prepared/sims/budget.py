"""Task AM outer wall accounting and process-group hard timeouts."""
import datetime
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
LOG = HERE / "budget.jsonl"
LIMITS = {"pilot": 200.0, "a": 600.0, "b": 2200.0}


def run(stage, timeout, argv):
    began = time.monotonic()
    utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    rows = [json.loads(line) for line in LOG.read_text().splitlines()] if LOG.exists() else []
    remaining = min(3000-sum(row["wall_seconds"] for row in rows),
                    LIMITS[stage]-sum(row["wall_seconds"] for row in rows if row["stage"] == stage))
    if remaining <= 0:
        raise RuntimeError("budget exhausted")
    hard_timeout = min(float(timeout), remaining)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    process = subprocess.Popen(argv, cwd=HERE, start_new_session=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               env={**os.environ, "OPENBLAS_NUM_THREADS": "1",
                                    "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=hard_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    row = dict(stage=stage, started_utc=utc,
               ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               argv=argv, hard_timeout_seconds=hard_timeout,
               wall_seconds=time.monotonic()-began,
               cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
               timed_out=timed_out, returncode=process.returncode, stdout=stdout, stderr=stderr)
    with LOG.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if timed_out or process.returncode:
        raise RuntimeError("child failed")
    if os.environ.get("AM_SEAL") == "1":
        import finalize
        finalize.seal()
    return row


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    run(sys.argv[1], float(sys.argv[2]), sys.argv[3:])
