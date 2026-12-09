"""Task AM input adapter and four-category decisions using copied AI analysis."""
import csv
import json
import math
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np

import replot as ai

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
SEED = 1520261209


def write(name, rows):
    ai.write_csv(name, rows)


def load_new(summary):
    result = {}
    for file in sorted({row["file"] for row in summary if row["status"] == "pass"}):
        rows = [json.loads(line) for line in ai.read_input(HERE / file).splitlines()]
        first = rows[0]
        assert len(rows) >= 8 and all(row["paths"] >= 64 for row in rows)
        rng = np.random.default_rng([SEED, int(first["kernel"] == "equal"),
                                     first["model"], first["M"]])
        weights = rng.multinomial(len(rows), np.full(len(rows), 1/len(rows)), ai.N_BOOT)
        exposure = np.array([row["S"] for row in rows])
        series = "sym" if first["model"] else "asym21" if first["direction"] else "asym12"
        for coordinate in (0, 1):
            summary_row = next(row for row in summary if row["file"] == file
                               and row["coordinate"] == f"xi{coordinate+1}")
            assert summary_row["status"] == "pass"
            successes = np.array([row["crossings"]*row["estimates"][coordinate]["p"] for row in rows])
            draws = np.log((weights @ exposure)/(weights @ successes))
            root_min = int(summary_row["min_root_ancestors"])
            path_min = int(summary_row["min_path_ancestors"])
            assert min(root_min, path_min) >= 20
            cell = dict(
                kernel=first["kernel"], series=series, label=f"xi{coordinate+1}", M=first["M"],
                paths=first["paths"]*len(rows), S=float(exposure.sum()), n=float(successes.sum()),
                log_tau=math.log(float(summary_row["tau"])),
                log_exact_lo=math.log(float(summary_row["lo"])),
                log_exact_hi=math.log(float(summary_row["hi"])),
                log_lower_95=None, first_S=None, first_S_fraction=None, first_exits=None,
                first_exit_fraction=None, incident_n=None, only_first=False,
                first_dominated=False, low_count=False, eligible=True,
                flag="", boot_zero_exit_fraction=0.0, source="round15_prepared_FFS", files=file,
                repeats=len(rows), independent_source_paths_per_repeat=first["paths"],
                min_root_ancestors=root_min, min_path_ancestors=path_min,
            )
            result[first["kernel"], series, cell["label"], first["M"]] = cell, draws
    return result


def four_category(alignments, differences):
    details, verdicts = [], []
    for label in ai.LABELS:
        for method in ("linear_N", "linear_logN"):
            checks = []
            for kappa in (0, 1):
                selected = sorted(
                    [row for row in alignments if row["series"] == "sym"
                     and row["label"] == label and row["alignment"] == "S"
                     and row["method"] == method and row["kappa"] == kappa and row["eligible"]],
                    key=lambda row: row["Neff"])[-2:]
                above = below = upward = False
                change_lo = change_hi = None
                if len(selected) == 2:
                    left, right = selected
                    d0 = differences["S", "sym", label, method, kappa, left["M"]]
                    d1 = differences["S", "sym", label, method, kappa, right["M"]]
                    change_lo, change_hi = ai.interval(d1-d0)
                    above = all(row["difference_lo"] > 0 for row in selected)
                    below = all(row["difference_hi"] < 0 for row in selected) and (
                        right["difference"] <= left["difference"])
                    upward = all(row["difference"] < 0 for row in selected) and (
                        right["difference"] > left["difference"]) and change_lo > 0
                checks.append((above, below, upward))
                for row in selected:
                    details.append(dict(coordinate=label, method=method, kappa=kappa,
                                        M=row["M"], Neff=row["Neff"],
                                        equal_M_lo=row["equal_M_lo"], equal_M_hi=row["equal_M_hi"],
                                        difference=row["difference"], lo=row["difference_lo"],
                                        hi=row["difference_hi"], adjacent_change_lo=change_lo,
                                        adjacent_change_hi=change_hi))
            if all(check[0] for check in checks):
                verdict = "平滑对齐下倒数窗反超"
            elif all(check[1] for check in checks):
                verdict = "平滑对齐下倒数窗仍更易逃逸"
            elif all(check[2] for check in checks):
                verdict = "趋势支持反超但未到"
            else:
                verdict = "不能判定"
            verdicts.append(dict(coordinate=label, method=method, verdict=verdict,
                                 scope="qualified old data plus completed round15 validation"))
    return details, verdicts


def growth(cells, neff):
    rows = []
    for label in ai.LABELS:
        baseline, baseline_draws = cells["recip", "sym", label, 40]
        extensions = [(cell, draws) for cell, draws in ai.ordered(cells, "recip", "sym", label)
                      if cell["M"] > 40 and cell["eligible"] and cell["source"] == "round15_prepared_FFS"]
        for alignment in ("P", "S"):
            x0 = neff["recip", 40][f"Neff_{alignment}"]
            monotone = True
            previous = baseline["log_tau"]/x0
            for cell, draws in extensions:
                x = neff["recip", cell["M"]][f"Neff_{alignment}"]
                value = cell["log_tau"]/x
                monotone = monotone and value > previous
                previous = value
                lo, hi = ai.interval(draws/x-baseline_draws/x0)
                rows.append(dict(coordinate=label, alignment=alignment, M=cell["M"],
                                 normalized=value, baseline=baseline["log_tau"]/x0,
                                 difference_lo=lo, difference_hi=hi, monotone=monotone,
                                 verdict="支持 ln tau 快于 (log M)^2" if monotone and lo > 0 else "不能判定"))
            if not extensions:
                rows.append(dict(coordinate=label, alignment=alignment, M="",
                                 normalized="", baseline=baseline["log_tau"]/x0,
                                 difference_lo="", difference_hi="", monotone="",
                                 verdict="不能判定，未得到合格的新延伸格"))
    return rows


def plots(archived, new, merged, neff, alignments):
    for alignment in ("P", "S"):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
        for ax, series in zip(axes, ai.SERIES):
            for kernel in ("recip", "equal"):
                color = ai.COLORS[kernel]
                points = [(cell, draws) for cell, draws in archived.values()
                          if cell["kernel"] == kernel and cell["series"] == series
                          and cell["label"] == "r25_w6" and cell["log_tau"] is not None]
                for cell, _ in points:
                    x = neff[kernel, cell["M"]][f"Neff_{alignment}"]
                    y = cell["log_tau"]
                    lo, hi = cell["log_exact_lo"], cell["log_exact_hi"]
                    ax.errorbar(x, y, yerr=[[y-lo], [hi-y]], fmt="o" if cell["eligible"] else "x",
                                mfc="white", color=color, capsize=2, ms=4, alpha=.8)
                for label, marker, offset in (("xi1", "s", -.05), ("xi2", "^", .05)):
                    points = ai.ordered(new, kernel, series, label)
                    for cell, _ in points:
                        x = neff[kernel, cell["M"]][f"Neff_{alignment}"]
                        y = cell["log_tau"]
                        ax.errorbar(x+offset, y,
                                    yerr=[[y-cell["log_exact_lo"]], [cell["log_exact_hi"]-y]],
                                    fmt=marker, color=color, ms=4, capsize=2)
            ax.set(title=ai.TITLES[series], xlabel=rf"$N_{{\rm eff}}^{{{alignment}}}$",
                   ylabel=r"$\ln\,\hat\tau$")
            ax.grid(alpha=.2)
        handles = [
            ai.Line2D([], [], color=ai.COLORS["recip"], marker="o", mfc="white", ls="", label="reciprocal, direct"),
            ai.Line2D([], [], color=ai.COLORS["equal"], marker="o", mfc="white", ls="", label="equal, direct"),
            ai.Line2D([], [], color="gray", marker="s", ls="", label="prepared FFS, xi1"),
            ai.Line2D([], [], color="gray", marker="^", ls="", label="prepared FFS, xi2"),
            ai.Line2D([], [], color="gray", marker="x", ls="", label="flagged direct diagnostic"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8)
        fig.savefig(OUT/"figs"/f"tau_{alignment}.png", dpi=170)
        plt.close(fig)
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
        for j, series in enumerate(ai.SERIES):
            for kappa in (0, 1):
                ax = axes[kappa, j]
                for label, marker in (("xi1", "s"), ("xi2", "^")):
                    subset = sorted([row for row in alignments if row["alignment"] == alignment
                                     and row["method"] == "linear_N" and row["series"] == series
                                     and row["label"] == label and row["kappa"] == kappa
                                     and row["eligible"]], key=lambda row: row["Neff"])
                    x = [row["Neff"] for row in subset]
                    y = [row["difference"] for row in subset]
                    lo = [row["difference"]-row["difference_lo"] for row in subset]
                    hi = [row["difference_hi"]-row["difference"] for row in subset]
                    ax.errorbar(x, y, yerr=[lo, hi], marker=marker, ms=4, capsize=2, label=label)
                ax.axhline(0, color="black", lw=.7)
                ax.set(title=f"{ai.TITLES[series]}, kappa={kappa}",
                       xlabel=rf"$N_{{\rm eff}}^{{{alignment}}}$", ylabel="reciprocal minus equal")
                ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.savefig(OUT/"figs"/f"difference_{alignment}.png", dpi=170)
        plt.close(fig)


def main():
    began = time.monotonic()
    for folder in ("tables", "figs"):
        (OUT/folder).mkdir(exist_ok=True)
    ai.OUT = OUT
    ai.TITLES["sym"] = "Baseline symmetric"
    archived = ai.load_cells()
    with (OUT/"tables/validation.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    new = load_new(summary)
    merged = {}
    for key, (cell, draws) in archived.items():
        if cell["label"] != "r25_w6":
            continue
        for label in ("xi1", "xi2"):
            item = {**cell, "label": label}
            merged[key[0], key[1], label, key[3]] = item, draws
    merged.update(new)
    ai.LABELS = ("xi1", "xi2")
    neff = {}
    for kernel, _, _, m in merged:
        if (kernel, m) not in neff:
            neff[kernel, m] = ai.effective_samples(kernel, m)
    alignments, differences = ai.build_alignments(merged, neff)
    write("neff", list(neff.values()))
    for method, name in (("linear_N", "aligned_linear"), ("linear_logN", "aligned_loglinear")):
        write(name, [row for row in alignments if row["method"] == method])
    details, verdicts = four_category(alignments, differences)
    write("decision_points", details)
    write("verdicts", verdicts)
    write("aj_growth", growth(merged, neff))
    cell_rows = []
    for cell, _ in merged.values():
        cell_rows.append({key:cell.get(key, "") for key in (
            "kernel", "series", "label", "M", "source", "log_tau", "log_exact_lo",
            "log_exact_hi", "eligible", "first_dominated", "first_S_fraction",
            "flag", "repeats", "min_root_ancestors", "min_path_ancestors")})
    write("merged_cells", cell_rows)
    plots(archived, new, merged, neff, alignments)
    write("input_inventory", list(ai.INPUTS.values()))
    runtime = dict(seconds=time.monotonic()-began, seed=SEED,
                   bootstrap_replicates=ai.N_BOOT, archived_cells=len(archived),
                   qualified_new_coordinate_cells=len(new), merged_cells=len(merged))
    (HERE/"alignment_runtime.json").write_text(json.dumps(runtime, indent=2)+"\n")
    print(json.dumps(dict(runtime=runtime, verdicts=verdicts), ensure_ascii=False))


if __name__ == "__main__":
    main()
