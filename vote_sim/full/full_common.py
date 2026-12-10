"""Bindings, fixed design, and output paths for BE stage 2."""
import csv
import ctypes as ct
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from common import DESIGN_DATA, design_sha, utc

assert design_sha() == '02aad97f6ed71fdd11fb056749357258e1b9d5fea6931ba98ef69ff4c7b8cd3b'


def read_csv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None, append=False):
    path = Path(path)
    rows = list(rows)
    if not rows and fields is None:
        return
    header = not (append and path.exists())
    with path.open('a' if append else 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        if header:
            writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def block_clock(block, seconds):
    path = ROOT / f'{block}_clock.json'
    if not path.exists():
        write_json(path, dict(start_utc=utc(), start_monotonic=time.monotonic(), limit_s=seconds))
    record = json.loads(path.read_text())
    return record['start_monotonic'] + record['limit_s']


def params(model, down=False):
    p = model['parameters']
    bump = model['input_bump'] or dict(amplitude=0, center=.5, half_width=1)
    return np.array([p['p_herder'], p['q_independent'], bump['amplitude'],
                     bump['center'], bump['half_width'], down], dtype=float)


def engine():
    lib = ct.CDLL(str(ROOT/'engine_full.dylib'))
    i, b, d, u64, i64 = ct.c_int, ct.c_void_p, ct.c_double, ct.c_uint64, ct.c_int64
    lib.deterministic.argtypes = [i,i,i,i,d,d,d,b,b,i,i,i,b]
    lib.deterministic.restype = i
    lib.age_cohort.argtypes = [i,d,d,d,b,d,b,u64,i,b,b,b,b,b,b,d,b,b]
    lib.age_cohort.restype = None
    lib.finite_path.argtypes = [i,i,b,b,b,b,d,d,d,d,d,b,d,b,i64,u64,d,b]
    lib.finite_path.restype = None
    return lib
