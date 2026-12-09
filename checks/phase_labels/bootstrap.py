#!/usr/bin/env python3
"""Paired path-bootstrap summary for the already simulated V4 records."""
import csv
import math
import random
from collections import defaultdict


def main():
    with open("data/paired_paths.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        key = (row["model"], row["kernel"], int(row["M"]),
               float(row["alpha"]), row["direction"])
        groups[key].append((float(row["occupation_label_time"]),
                            float(row["sim_label_time"]),
                            int(row["occupation_censored"]),
                            int(row["sim_censored"])))
    result = []
    for key, pairs in sorted(groups.items()):
        occ_mean = sum(x[0] for x in pairs) / len(pairs)
        sim_mean = sum(x[1] for x in pairs) / len(pairs)
        ratio = occ_mean / sim_mean if sim_mean else math.nan
        rng = random.Random(26042026 + key[2] * 31 + int(key[3] * 1000))
        boot = []
        for _ in range(2000):
            sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
            denominator = sum(x[1] for x in sample)
            if denominator:
                boot.append(sum(x[0] for x in sample) / denominator)
        boot.sort()
        lo = boot[int(.025 * (len(boot) - 1))] if boot else math.nan
        hi = boot[int(.975 * (len(boot) - 1))] if boot else math.nan
        result.append(dict(model=key[0], kernel=key[1], M=key[2], alpha=key[3],
                           direction=key[4], paths=len(pairs),
                           ratio_of_mean_capped_times=ratio,
                           paired_bootstrap_lo=lo, paired_bootstrap_hi=hi,
                           sim_censored=sum(x[3] for x in pairs),
                           occupation_censored=sum(x[2] for x in pairs),
                           horizon="5000; right censoring replaced by horizon"))
    with open("data/paired_ratio.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
