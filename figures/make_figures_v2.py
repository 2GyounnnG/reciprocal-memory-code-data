#!/usr/bin/env python3
"""New Letter figures (Claude, 2026-12-09, after the author's 21:33 PST decision).

Reads existing project data only; runs no simulation.
    python3 make_figures_v2.py
Outputs: pdf/figL1_two_clocks.pdf, pdf/figL3_history.pdf, pdf/figL4_vote.pdf,
         .cache/*.png for checking, figure_numbers_v2.json (every plotted number).
"""
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUT = HERE / "pdf"; CACHE = HERE / ".cache"
OUT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)

BASE, SMALL, TICK = 9, 8, 7
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
    "legend.fontsize": SMALL, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "axes.titleweight": "regular", "axes.titlelocation": "left", "axes.titlepad": 5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "lines.linewidth": 1.3, "lines.markersize": 4.5,
    "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
BLUE, ORANGE, GREEN, GREY, DARK = "#0072B2", "#E69F00", "#009E73", "#8C8C8C", "#333333"

USED, NUM = {}, {}
def src(rel):
    p = WORK / rel
    USED[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def rows(rel):
    with open(src(rel), newline="") as fh:
        return list(csv.DictReader(fh))
def letter(ax, s, dx=-0.20, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=BASE + 1, fontweight="bold", va="bottom", ha="left")
def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(CACHE / f"{name}.png")
    plt.close(fig)
def ebar(ax, x, y, lo, hi, color, marker, label=None, mfc=None, ms=4.5):
    x, y, lo, hi = map(np.asarray, (x, y, lo, hi))
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=marker, color=color, mfc=color if mfc is None else mfc,
                mec=color, ms=ms, lw=0.8, capsize=0, label=label, zorder=3)

# ------------------------------------------------------------------ Fig. L1
def figL1():
    cc = [r for r in rows("clocks/full/crossing_count_summaries.csv")
          if r["model"] == "sym" and r["escape"] == "smooth_hysteresis" and int(r["paths"]) == 200]
    tm = {(r["kernel"], int(r["M"])): float(r["restricted_mean_to_H"])
          for r in rows("clocks/full/time_summaries.csv")
          if r["model"] == "sym" and r["metric"] == "smooth_hysteresis" and int(r["count_right_censored"]) == 0}
    ser = {}
    for k in ("recip", "equal"):
        d = sorted((int(r["M"]), float(r["mean_completed_excursions"]), float(r["mean_bootstrap_ci95_low"]),
                    float(r["mean_bootstrap_ci95_high"])) for r in cc if r["kernel"] == k)
        ser[k] = np.array(d)
    NUM["L1"] = {k: [dict(M=int(a), mean=b, lo=c, hi=d, mean_switch_time=tm[(k, int(a))]) for a, b, c, d in ser[k]]
                 for k in ser}
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.7), gridspec_kw=dict(hspace=0.62))
    ax = axs[0]
    ebar(ax, ser["recip"][:, 0], ser["recip"][:, 1], ser["recip"][:, 2], ser["recip"][:, 3], BLUE, "o")
    ebar(ax, ser["equal"][:, 0], ser["equal"][:, 1], ser["equal"][:, 2], ser["equal"][:, 3], GREY, "s")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(2.5, 70); ax.set_ylim(0.3, 25)
    ax.set_xticks([3, 5, 10, 20, 50]); ax.set_xticklabels(["3", "5", "10", "20", "50"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("memory depth $M$"); ax.set_ylabel("failed crossings per switch")
    ax.text(33, 9.5, "reciprocal", color=BLUE, fontsize=SMALL, ha="right")
    ax.text(27, 0.38, "equal weights", color=GREY, fontsize=SMALL, ha="left")
    letter(ax, "a")
    ax = axs[1]
    for k, col, mk in (("recip", BLUE, "o"), ("equal", GREY, "s")):
        t = np.array([tm[(k, int(m))] for m in ser[k][:, 0]])
        ebar(ax, t, ser[k][:, 1], ser[k][:, 2], ser[k][:, 3], col, mk)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.3, 25); ax.set_xlim(10, 5e6)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("mean switching time"); ax.set_ylabel("failed crossings per switch")
    letter(ax, "b")
    save(fig, "figL1_two_clocks")

# ------------------------------------------------------------------ Fig. L3
def figL3():
    A = [r for r in rows("pulse2/full/A_curves.csv") if r["t0"] == "1000000" and r["endpoint"] == "T10"]
    fits = {r["target"]: r for r in rows("pulse2/full/A_fits.csv") if r["t0"] == "1000000" and r["endpoint"] == "T10"}
    C = [r for r in rows("pulse2/full/C_thresholds.csv") if r["figure"] == "fig2" and r["endpoint"] == "mc10"]
    Bf = {r["cell"]: r for r in rows("pulse2/full/B_v2_fits.csv") if r["endpoint"] == "T10"}
    plan = json.loads(src("pulse2/full/B_v2_plan.json").read_text())
    anch = {a["cell"]: a for a in plan["deterministic_anchors"]}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw=dict(wspace=0.42, width_ratios=[1.25, 1, 1.05]))
    # (a) same release field, different fate
    ax = axs[0]; NUM["L3a"] = {}
    for tgt, col, lab in (("at_mc", BLUE, "0.956"), ("mid_share", ORANGE, "0.303"), ("high_share", GREEN, "0.120")):
        d = sorted((float(r["w"]), float(r["proportion"]), float(r["lo95"]), float(r["hi95"]),
                    int(r["hits"]), int(r["denominator"])) for r in A if r["target"] == tgt)
        d = np.array(d); wc = float(fits[tgt]["deterministic_w_c"]); w50 = float(fits[tgt]["w50"])
        ax.plot(d[:, 0], d[:, 1], "-", color=col, lw=0.8, zorder=2)
        ebar(ax, d[:, 0], d[:, 1], d[:, 2], d[:, 3], col, "o", ms=3.5)
        ax.axvline(wc, color=col, lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.text(wc - 0.004, 1.07, lab, color=col, fontsize=SMALL, ha="center", va="bottom")
        NUM["L3a"][tgt] = dict(release_field=float(fits[tgt]["phi_target"]), w_c=wc, w50=w50,
                               arms=[dict(w=a, hits=int(h), n=int(n)) for a, _, _, _, h, n in d])
    ax.set_xlim(0.655, 0.925); ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("rewritten share $w$"); ax.set_ylabel("fraction switched")
    ax.text(0.655, 1.19, "release field", color=DARK, fontsize=SMALL, ha="left", va="bottom")
    letter(ax, "a", dx=-0.22, dy=1.16)
    # (b) age scan
    ax = axs[1]
    t0 = np.array([float(r["t0"]) for r in C]); wc = np.array([float(r["w_c"]) for r in C])
    w50 = np.array([float(r["w50"]) for r in C]); lo = np.array([float(r["w50_lo"]) for r in C]); hi = np.array([float(r["w50_hi"]) for r in C])
    y12 = float(C[0]["y"])
    ax.axhline(y12, color=DARK, lw=0.9, ls=(0, (1, 1.5)))
    ax.plot(t0, wc, "-", color=GREY, lw=1.3)
    ebar(ax, t0, w50, lo, hi, BLUE, "o")
    ax.set_xscale("log"); ax.set_ylim(0.700, 0.748); ax.set_xlim(5e3, 2e7)
    ax.set_xlabel("age $t_0$"); ax.set_ylabel("share at threshold")
    ax.text(1.6e7, y12 + 0.0012, "$y$", color=DARK, fontsize=SMALL, ha="right", va="bottom")
    ax.text(7e3, 0.7365, "measured $w_{50}$", color=BLUE, fontsize=SMALL, ha="left")
    ax.text(1.6e7, 0.7105, "noiseless $w_c$", color=GREY, fontsize=SMALL, ha="right")
    NUM["L3b"] = dict(y=y12, ages=[dict(t0=a, w_c=b, w50=c) for a, b, c in zip(t0, wc, w50)])
    letter(ax, "b", dx=-0.30, dy=1.16)
    # (c) one-sided family, both directions
    ax = axs[2]
    members = ["right_1", "right_2", "baseline", "right_3", "right_4"]
    xs = np.arange(len(members)); NUM["L3c"] = {}
    for d, col, mk in (("1_to_2", BLUE, "o"), ("2_to_1", ORANGE, "s")):
        w = [float(Bf[f"{m}_{d}"]["w50"]) for m in members]
        c = [anch[f"{m}_{d}"]["w10"] for m in members]
        ax.plot(xs, c, "_", color=col, ms=11, mew=1.3, zorder=2)
        ax.plot(xs, w, mk, color=col, ms=4.5, zorder=3)
        NUM["L3c"][d] = [dict(member=m, y=anch[f"{m}_{d}"]["y"], w_c=cc, w50=ww) for m, cc, ww in zip(members, c, w)]
    ax.set_xticks(xs); ax.set_xticklabels(["R1", "R2", "base", "R3", "R4"])
    ax.set_xlim(-0.6, 4.6); ax.set_ylim(0.64, 0.90)
    ax.set_xlabel("drift modified above $j_u$"); ax.set_ylabel("share at threshold")
    ax.text(4.5, 0.872, r"$2\to1$", color=ORANGE, fontsize=SMALL, ha="right")
    ax.text(4.5, 0.730, r"$1\to2$", color=BLUE, fontsize=SMALL, ha="right")
    letter(ax, "c", dx=-0.28, dy=1.16)
    save(fig, "figL3_history")

# ------------------------------------------------------------------ Fig. L4
def figL4():
    F = [r for r in rows("vote_sim/full/C_failures.csv") if r["model"] == "symmetric" and r["usable"] == "1"]
    P = [r for r in rows("vote_sim/full/B_arm_proportions.csv")
         if r["cell"] == "matched_1000000" and r["outcome"] == "success_mc10"]
    T = {round(float(r["target"]), 4): r for r in rows("vote_sim/full/B3_thresholds.csv")
         if r["cell"] == "matched_1000000" and r["outcome"] == "success_mc10"}
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.7), gridspec_kw=dict(hspace=0.72))
    ax = axs[0]; NUM["L4a"] = {}
    for k, col, mk in (("reciprocal", BLUE, "o"), ("equal", GREY, "s")):
        d = np.array(sorted((int(r["r"]), float(r["mean_failures"]), float(r["failure_ci_low"]), float(r["failure_ci_high"]),
                             float(r["switch_mean"])) for r in F if r["kernel"] == k))
        ebar(ax, d[:, 0], d[:, 1], d[:, 2], d[:, 3], col, mk)
        NUM["L4a"][k] = [dict(r=int(a), mean=b, lo=c, hi=e, mean_switch_steps=s) for a, b, c, e, s in d]
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(5, 160); ax.set_ylim(0.3, 60)
    ax.set_xticks([6, 10, 20, 50, 100]); ax.set_xticklabels(["6", "10", "20", "50", "100"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("reference window $r$"); ax.set_ylabel("failed crossings per switch")
    ax.text(62, 24, "reciprocal", color=BLUE, fontsize=SMALL, ha="right")
    ax.text(30, 0.42, "equal weights", color=GREY, fontsize=SMALL, ha="left")
    letter(ax, "a")
    ax = axs[1]; NUM["L4b"] = {}
    for tgt, col, lab in ((0.6872, BLUE, "0.687"), (0.6, ORANGE, "0.60"), (0.55, GREEN, "0.55")):
        d = np.array(sorted((float(r["w"]), float(r["success_fraction"]), float(r["ci_low"]), float(r["ci_high"]),
                             int(r["hits"]), int(r["n"])) for r in P if abs(float(r["target"]) - tgt) < 1e-3))
        wc = float(T[tgt]["w_c"]); w50 = float(T[tgt]["w50"])
        ax.plot(d[:, 0], d[:, 1], "-", color=col, lw=0.8, zorder=2)
        ebar(ax, d[:, 0], d[:, 1], d[:, 2], d[:, 3], col, "o", ms=3.5)
        ax.axvline(wc, color=col, lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.text(wc - 0.004, 1.07, lab, color=col, fontsize=SMALL, ha="center", va="bottom")
        NUM["L4b"][lab] = dict(w_c=wc, w50=w50, arms=[dict(w=a, hits=int(h), n=int(n)) for a, _, _, _, h, n in d])
    ax.set_xlim(0.745, 0.96); ax.set_ylim(-0.04, 1.04); ax.set_xticks([0.75, 0.80, 0.85, 0.90, 0.95])
    ax.set_xlabel("rewritten share $w$"); ax.set_ylabel("fraction switched")
    ax.text(0.745, 1.19, "release field", color=DARK, fontsize=SMALL, ha="left", va="bottom")
    letter(ax, "b", dy=1.16)
    save(fig, "figL4_vote")

if __name__ == "__main__":
    figL1(); figL3(); figL4()
    (HERE / "figure_numbers_v2.json").write_text(json.dumps(dict(numbers=NUM, inputs=USED), indent=1, default=float))
    for k, v in USED.items(): print(v[:16], k)
