"""Check raw paths and thresholds; inventory the final deliverables."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def timings():
    categories = defaultdict(list)
    all_records = rows(HERE / "budget.jsonl")
    seeds = set()
    for r in all_records:
        assert r["group_gone"] and not r["timed_out"]
        if "kernel" not in r:
            categories[" ".join(r["command"][:4])].append(r)
            continue
        assert r["returncode"] == 0
        categories[r["stage"] + "_" + r["kernel"]].append(r)
        raw = rows(HERE / r["command"][2])
        path_seeds = {p["seed"] for p in raw}
        assert path_seeds == set(range(r["seed"], r["seed"]+r["reps"]))
        assert len(raw) == len(path_seeds)
        assert not seeds.intersection(path_seeds)
        seeds.update(path_seeds)
        assert all((p["burn"], p["span"]) == (20000, r["span"]) for p in raw)
        assert r["sim"]["candidates"] == sum(p["proposals"] for p in raw)
        assert r["n"] == [sum(p["labels"][0]["switches"][k] for p in raw) for k in range(2)]

    total = 0
    for category, runs in categories.items():
        wall = sum(r["wall_seconds"] for r in runs)
        inner = sum(r["sim"]["wall"] for r in runs if "sim" in r)
        cpu = sum(r["sim"]["cpu"] for r in runs if "sim" in r)
        candidates = sum(r["sim"]["candidates"] for r in runs if "sim" in r)
        total += wall
        msg = f"{category}: {len(runs)} jobs, watchdog wall {wall:.3f} s"
        if inner:
            msg += f"; inner {inner:.3f} s, {cpu/inner:.2f} effective cores, {candidates/inner/1e6:.2f} M candidates/s"
        print(msg)
    print(f"{len(all_records)} jobs, {total:.3f} s, UTC {all_records[0]['start_utc']} to {all_records[-1]['end_utc']}")
    assert total < 1800
    old_intervals = disjoint = 0
    for filename in ("historical_audit", "equal_asym12", "equal_asym21", "equal_sym",
                     "recip_asym12", "recip_asym21", "recip_sym", "sym_directions"):
        with (ROOT / "tables" / f"{filename}.csv").open() as stream:
            for row in csv.DictReader(stream):
                assert bool(row["tau"]) == (int(row["n"]) >= 30)
                assert bool(row["exact_lo"]) == bool(row["exact_hi"]) == bool(row["tau"])
                if row["tau"]:
                    assert float(row["exact_lo"]) <= float(row["tau"]) <= float(row["exact_hi"])
                    assert abs(float(row["tau"])*int(row["n"])-float(row["S"])) < 1e-4
                if filename == "historical_audit" and row["round8_lo"]:
                    old_intervals += 1
                    disjoint += max(float(row["round8_lo"]), float(row["exact_lo"])) > min(
                        float(row["round8_hi"]), float(row["exact_hi"]))
    print(f"Z0 interval checks: {old_intervals} historic bootstrap/Poisson pairs, {disjoint} disjoint.")


def inventory():
    report = ROOT / "REPORT_Z.md"
    assert len(report.read_text().splitlines()) <= 80
    out = ROOT / "FILES.tsv"

    def describe(path):
        raw = path.read_bytes()
        return path.relative_to(ROOT).as_posix(), len(raw), hashlib.sha256(raw).hexdigest()

    files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and p != out]
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("path", "bytes", "sha256"))
        writer.writerows(describe(p) for p in files)
    with out.open() as stream:
        manifest = [(r["path"], int(r["bytes"]), r["sha256"]) for r in csv.DictReader(stream, delimiter="\t")]
    assert manifest == [describe(p) for p in files]
    assert report.is_file() and (ROOT / "NUMERICS_v7.md").is_file()
    print(f"Verified {len(manifest)} files. Manifest itself: {describe(out)}")
    for name, size, digest in manifest:
        if "/" not in name:
            print(name, size, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("timings", "inventory"))
    if parser.parse_args().mode == "timings":
        timings()
    else:
        inventory()
