"""Summarize independent FFS repeats, enforce AJ gates, and plot CSV inputs."""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tables"
OUT.mkdir(exist_ok=True)
OLD = HERE.parents[1] / "stationary" / "tables"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(name, rows, fields=None):
    with (OUT/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio_jackknife(rows, coordinate):
    exposure = np.array([row["S"] for row in rows])
    successes = np.array([row["crossings"]*row["estimates"][coordinate]["p"] for row in rows])
    value = exposure.sum()/successes.sum()
    deleted = (exposure.sum()-exposure)/(successes.sum()-successes)
    se = np.sqrt((len(rows)-1)/len(rows)*np.square(deleted-deleted.mean()).sum())
    logs = np.log(deleted)
    log_se = np.sqrt((len(rows)-1)/len(rows)*np.square(logs-logs.mean()).sum())
    half = t.ppf(.975,len(rows)-1)*log_se
    return value, se, value*np.exp(-half), value*np.exp(half), deleted


def easy():
    rows = records(HERE/"easy_check.jsonl")
    results = []
    for coordinate in (0,1):
        split = np.array([row["estimates"][coordinate]["p"] for row in rows])
        direct = np.array([row["easy_direct"][coordinate]["successes"] /
                           row["easy_direct"][coordinate]["trials"] for row in rows])
        difference = split-direct
        se = difference.std(ddof=1)/np.sqrt(len(rows))
        half = t.ppf(.975,len(rows)-1)*se
        result = dict(coordinate=f"xi{coordinate+1}", repeats=len(rows),
                      split_mean=split.mean(), direct_mean=direct.mean(),
                      difference=difference.mean(), paired_se=se,
                      difference_lo=difference.mean()-half, difference_hi=difference.mean()+half,
                      z=difference.mean()/se, passed=bool(abs(difference.mean()/se)<=2.5))
        results.append(result)
    write("easy_check.csv",results)
    print(json.dumps(results))
    return all(row["passed"] for row in results)


def reference():
    lookup = {}
    rows = []
    for kernel in ("recip","equal"):
        for series in ("sym","asym12","asym21"):
            with (OLD/f"{kernel}_{series}.csv").open() as stream:
                for row in csv.DictReader(stream):
                    if row["label"]!="r25_w6" or not row["tau"]:
                        continue
                    key = kernel,series,int(row["M"])
                    lookup[key] = row
                    rows.append(dict(kernel=kernel,series=series,M=int(row["M"]),
                                     tau=float(row["tau"]),lo=float(row["boot_lo"]),
                                     hi=float(row["boot_hi"]),source="round10"))
    write("direct_reference.csv",rows)
    return lookup


def direct_summary(rows):
    exposure = np.array([row["S"] for row in rows])
    exits = np.array([row["direct_exits"] for row in rows])
    if exits.sum()<30 or len(rows)<8 or np.any(exits.sum()-exits == 0):
        return dict(prepared_direct_exits=int(exits.sum()), prepared_direct_tau="",
                    prepared_direct_se="", prepared_z_stationary="")
    value = exposure.sum()/exits.sum()
    deleted = (exposure.sum()-exposure)/(exits.sum()-exits)
    se = np.sqrt((len(rows)-1)/len(rows)*np.square(deleted-deleted.mean()).sum())
    return dict(prepared_direct_exits=int(exits.sum()), prepared_direct_tau=value,
                prepared_direct_se=se, prepared_z_stationary="")


def summarize():
    lookup = reference()
    summary, repeats, levels = [], [], []
    gate = dict(stop=False,reason="",file="")
    paths = sorted(HERE.glob("a_*.jsonl"))+sorted(HERE.glob("b_*.jsonl"))
    for path in paths:
        rows = records(path)
        if not rows:
            continue
        first = rows[0]
        series = "sym" if first["model"] else "asym12" if first["direction"]==0 else "asym21"
        collapsed = any(est["collapsed"] for row in rows for est in row["estimates"])
        deleted = []
        entries = []
        for coordinate in range(max(len(row["estimates"]) for row in rows)):
            selected = [row for row in rows if len(row["estimates"])>coordinate]
            root_min = min(level["root_ancestors"] for row in selected
                           for level in row["estimates"][coordinate]["levels"])
            path_min = min(level["path_ancestors"] for row in selected
                           for level in row["estimates"][coordinate]["levels"])
            old = lookup.get((first["kernel"],series,first["M"]))
            old_value = float(old["tau"]) if old else ""
            old_se = (float(old["boot_hi"])-float(old["boot_lo"]))/(2*1.959963984540054) if old else ""
            prepared = direct_summary(selected)
            if prepared["prepared_direct_tau"] and old:
                prepared["prepared_z_stationary"] = (
                    prepared["prepared_direct_tau"]-old_value)/math.hypot(prepared["prepared_direct_se"],old_se)
            entry = dict(file=path.name,kernel=first["kernel"],series=series,M=first["M"],
                         coordinate=f"xi{coordinate+1}",repeats=len(selected),particles=first["particles"],
                         interfaces=first["interfaces"],paths_per_repeat=first["paths"],
                         span=first["span"],source_seed_start=first["source_seed"],
                         source_seed_stride=100000,tau="",se="",lo="",hi="",direct_tau=old_value,
                         direct_se=old_se,z_direct="",z_coordinates="",min_root_ancestors=root_min,
                         min_path_ancestors=path_min,**prepared,
                         status="ancestry_stop" if collapsed else "incomplete")
            if not collapsed and len(selected)>=8:
                value,se,lo,hi,jack = ratio_jackknife(selected,coordinate)
                z = (value-old_value)/math.hypot(se,old_se) if old else ""
                entry.update(tau=value,se=se,lo=lo,hi=hi,z_direct=z,
                             status="validation_retry_required" if old and abs(z)>2.5 else "pass")
                deleted.append(jack)
            entries.append(entry)
            for row in selected:
                est = row["estimates"][coordinate]
                repeats.append(dict(file=path.name,rep=row["rep"],kernel=row["kernel"],series=series,
                                    M=row["M"],coordinate=f"xi{coordinate+1}",source_seed=row["source_seed"],
                                    branch_seed=row["source_seed"]+10000*(coordinate+1),
                                    source_paths=row["paths"],particles=row["particles"],
                                    crossings=row["crossings"],S=row["S"],phi=row["crossings"]/row["S"],
                                    p=est["p"],
                                    tau=row["S"]/(row["crossings"]*est["p"])
                                    if est["p"] and not est["collapsed"] else "",
                                    direct_exits=row["direct_exits"],collapsed=est["collapsed"]))
                for level in est["levels"]:
                    levels.append(dict(file=path.name,rep=row["rep"],coordinate=f"xi{coordinate+1}",**level))
        if len(deleted)==2:
            difference = deleted[0]-deleted[1]
            se = np.sqrt((len(rows)-1)/len(rows)*np.square(difference-difference.mean()).sum())
            z = (entries[0]["tau"]-entries[1]["tau"])/se
            for entry in entries:
                entry["z_coordinates"] = z
                if abs(z)>2.5:
                    entry["status"] = "coordinate_stop"
        summary.extend(entries)
        for entry in entries:
            if entry["status"] in ("ancestry_stop","coordinate_stop","validation_retry_required"):
                gate.update(stop=True,reason=entry["status"],file=path.name)
    if summary:
        write("validation.csv",summary)
        write("repeats.csv",repeats)
        write("levels.csv",levels)
    (OUT/"gate.json").write_text(json.dumps(gate,indent=2)+"\n")
    print(json.dumps(dict(gate=gate,summary=summary[-2:]),ensure_ascii=False))
    return gate


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = HERE.parent/"figs"
    figures.mkdir(exist_ok=True)
    fig,ax = plt.subplots(figsize=(7.5,4.8))
    with (OUT/"direct_reference.csv").open() as stream:
        old = list(csv.DictReader(stream))
    with (OUT/"validation.csv").open() as stream:
        new = list(csv.DictReader(stream))
    colors = {"recip":"#2a6f97","equal":"#d47723"}
    for kernel in ("recip","equal"):
        rows = sorted([row for row in old if row["kernel"]==kernel and row["series"]=="sym"],
                      key=lambda row:int(row["M"]))
        m = np.array([float(row["M"]) for row in rows])
        x = (1+m)*np.log1p(m)**2/m if kernel=="recip" else m
        y = np.log([float(row["tau"]) for row in rows])
        lo = y-np.log([float(row["lo"]) for row in rows])
        hi = np.log([float(row["hi"]) for row in rows])-y
        ax.errorbar(x,y,yerr=[lo,hi],marker="o",mfc="white",color=colors[kernel],
                    linestyle="-",capsize=2,label=f"{kernel}, round 10")
        for coordinate,marker,offset in (("xi1","s",-.07),("xi2","^",.07)):
            rows = [row for row in new if row["kernel"]==kernel and row["series"]=="sym"
                    and row["coordinate"]==coordinate and row["tau"]]
            if not rows:
                continue
            m = np.array([float(row["M"]) for row in rows])
            x = (1+m)*np.log1p(m)**2/m if kernel=="recip" else m
            y = np.log([float(row["tau"]) for row in rows])
            lo = y-np.log([float(row["lo"]) for row in rows])
            hi = np.log([float(row["hi"]) for row in rows])-y
            ax.errorbar(x+offset,y,yerr=[lo,hi],marker=marker,color=colors[kernel],
                        linestyle="none",capsize=3,label=f"{kernel}, FFS {coordinate}")
    ax.set(xlabel=r"$N_{\rm eff}$",ylabel=r"$\ln\,\hat\tau$",
           title="Baseline symmetric model")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8,ncol=2)
    fig.tight_layout()
    fig.savefig(figures/"tau_neff.png",dpi=180)
    fig.savefig(figures/"tau_neff.pdf")
    plt.close(fig)


if __name__=="__main__":
    mode = sys.argv[1]
    if mode=="easy":
        if not easy():
            raise SystemExit("implementation check failed")
    elif mode=="summary":
        summarize()
    elif mode=="plot":
        plot()
