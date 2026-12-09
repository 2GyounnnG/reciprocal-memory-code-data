#!/usr/bin/env python3
"""Figures for the merged manuscript (Claude, 2026-12-09).

Reads existing project data only; runs no simulation.  Run from anywhere:
    python3 make_figures.py
Outputs: generated/pdf/fig*.pdf, generated/preview/fig*.png, generated/figure_numbers.json.
"""
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUT = HERE / "generated" / "pdf"; CACHE = HERE / "generated" / "preview"
OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(exist_ok=True)

# ---------- style (journal column 3.4 in, page 7.0 in; smallest text 7 pt) ----------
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
META = "#555555"

def letter(ax, s, dx=-0.20, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=BASE + 1, fontweight="bold",
            va="bottom", ha="left")

USED = {}
def src(rel):
    p = WORK / rel
    USED[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})  # no timestamp: reruns give identical files
    fig.savefig(CACHE / f"{name}.png")
    plt.close(fig)

# ---------- model ----------
def f_asym(x):
    v = np.tanh(x); return 1.2 * np.exp(v) - np.exp(-v)
def f_sym(x):
    v = np.tanh(x); return np.exp(v) - np.exp(-v)

def bisect(g, a, b, n=200):
    ga = g(a)
    for _ in range(n):
        m = 0.5 * (a + b); gm = g(m)
        if (gm > 0) == (ga > 0): a, ga = m, gm
        else: b = m
    return 0.5 * (a + b)

def roots(f):
    g = lambda x: f(x) - x
    return bisect(g, -6, -1), bisect(g, -1, 1), bisect(g, 1, 6)

def secant_min(f, j_from, lo, hi, n=400001):
    x = np.linspace(lo, hi, n)[1:-1]
    r = (x - j_from) / (f(x) - j_from)
    i = int(np.argmin(r)); return float(x[i]), float(r[i])

J1, JU, J2 = roots(f_asym)
MC12, Y12 = secant_min(f_asym, J1, JU, J2)
MC21, Y21 = secant_min(f_asym, J2, J1, JU)
S1, SU, S2 = roots(f_sym)
_, YSYM = secant_min(f_sym, S1, SU, S2)
assert abs(Y12 - 0.743443) < 2e-6 and abs(Y21 - 0.869403) < 2e-6 and abs(YSYM - 0.828791) < 2e-6, (Y12, Y21, YSYM)
assert abs(J1 + 2.200991) < 1e-6 and abs(JU + 0.170573) < 1e-6 and abs(J2 - 2.870896) < 1e-6

# =====================================================================
# Figure 1: geometric activation law (analytic; theorem values)
# =====================================================================
def fig1():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.05, 1.05, 0.9], "wspace": 0.62})
    # (a) share of memory weight in the most recent stretch u
    ax = axs[0]; M = 1e6
    u = np.logspace(0, 6, 600)
    ax.plot(u, np.log1p(u) / np.log1p(M), color=BLUE)
    ax.plot(u, u / M, color=GREY)
    ax.axhline(Y12, color=META, lw=0.7, ls=(0, (3, 2)))
    u_rec = (1 + M) ** Y12 - 1; u_eq = Y12 * M
    for uu, c in ((u_rec, BLUE), (u_eq, GREY)):
        ax.plot([uu, uu], [0, Y12], color=c, lw=0.8, ls=":")
        ax.plot([uu], [Y12], "o", color=c, ms=3.5)
    ax.set_xscale("log"); ax.set_xlim(1, 2.2e6); ax.set_ylim(0, 1.03)
    ax.set_xticks([1, 1e2, 1e4, 1e6]); ax.set_xticklabels(["1", "$10^2$", "$10^4$", "$M=10^6$"])
    ax.set_xlabel("length $u$ of most recent history"); ax.set_ylabel("share of memory weight")
    ax.text(1.6, 0.50, "reciprocal", color=BLUE, fontsize=BASE, ha="left", va="bottom")
    ax.text(1.6e4, 0.14, "equal\nweight", color=GREY, fontsize=BASE, ha="right", va="bottom", linespacing=0.95)
    ax.text(1.4, Y12 + 0.02, "share $y$", color=META, fontsize=SMALL, va="bottom")
    ax.text(u_rec * 0.75, 0.03, "$M^{y}$", color=BLUE, fontsize=SMALL, ha="right", va="bottom")
    ax.text(u_eq * 0.62, 0.03, "$yM$", color=GREY, fontsize=SMALL, ha="right", va="bottom")
    ax.set_title("Share $y$ of reciprocal memory\nsits in the last $M^{y}$ time units")
    letter(ax, "a", dx=-0.30)
    # (b) drift geometry and the two steepest secants
    ax = axs[1]
    x = np.linspace(-3.4, 4.0, 800)
    ax.plot(x, x, color="#BBBBBB", lw=0.8)
    ax.plot(x, f_asym(x), color=DARK)
    def secant(j, mc, color, ext):
        fm = float(f_asym(mc)); t = np.array([0.0, ext])
        ax.plot(j + t * (mc - j), j + t * (fm - j), color=color, lw=1.2)
        ax.plot([mc], [fm], "o", color=color, ms=4)
    secant(J1, MC12, BLUE, 1.18); secant(J2, MC21, ORANGE, 1.10)
    ax.plot([J1, J2], [J1, J2], "o", color=DARK, ms=4.5)
    ax.plot([JU], [JU], "o", mfc="white", mec=DARK, ms=4.5, mew=1.0)
    ax.set_xlim(-3.4, 4.0); ax.set_ylim(-3.2, 3.7)
    ax.set_xlabel(r"field $\Phi$"); ax.set_ylabel(r"net drift $f(\Phi)$")
    ax.text(J1 - 0.2, J1 - 0.3, "$j_1$", fontsize=SMALL, va="top", ha="right"); ax.text(J2 + 0.2, J2 - 0.45, "$j_2$", fontsize=SMALL, va="top")
    ax.text(JU + 0.3, JU - 0.55, "$j_u$", fontsize=SMALL, va="top")
    ax.text(-2.1, 0.55, "slope\n$1/y_{1\\to2}$", color=BLUE, fontsize=SMALL, ha="center", va="bottom", linespacing=1.0)
    ax.text(1.45, -1.35, "slope\n$1/y_{2\\to1}$", color="#B37700", fontsize=SMALL, ha="center", va="top", linespacing=1.0)
    ax.text(2.55, 3.62, "$f=\\Phi$", color="#999999", fontsize=SMALL, ha="right", va="top")
    ax.set_title("Exponent = inverse slope\nof the steepest secant")
    letter(ax, "b", dx=-0.30)
    # (c) proved exponents
    ax = axs[2]
    rows = [("equal weight", 1.0, GREY), ("reciprocal, $2\\to1$", Y21, ORANGE),
            ("reciprocal, symmetric", YSYM, GREEN), ("reciprocal, $1\\to2$", Y12, BLUE)]
    for i, (lab, val, c) in enumerate(rows):
        yy = len(rows) - 1 - i
        ax.plot([0, val], [yy, yy], color="#BBBBBB", lw=1.0, zorder=1)
        ax.plot([val], [yy], "o", color=c, ms=5.5, zorder=2)
        ax.text(val + 0.08, yy, f"{val:.2f}" if val < 1 else "1", fontsize=SMALL, va="center", ha="left")
        ax.text(0.02, yy + 0.2, lab, fontsize=SMALL, va="bottom", ha="left", color=DARK)
    ax.set_xlim(0, 1.32); ax.set_ylim(-0.5, len(rows) - 0.25)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("exponent of $M$ in\nlog mean escape time")
    ax.set_title("Proved escape exponents\n(benchmark models)")
    letter(ax, "c", dx=-0.17)
    save(fig, "fig1_geometry")

# =====================================================================
# Figure 2: controlled nucleation, age scaling (unlimited-history model)
# =====================================================================
def ell_star(t0, y=Y12):
    g = lambda l: math.log1p(l) - y * math.log1p(t0 + l)
    return bisect(g, 1.0, t0)

def baseline_series():
    r = json.loads(src("nucleation/comparison/results.json").read_text())
    prim = r["primary"]; rows = []
    for t in sorted(r["baseline"], key=int):
        e = r["baseline"][t]["endpoints"][prim]
        rows.append((int(t), e["ell50"]["value"], *e["ell50"]["ci95"], e["w50"]["value"], *e["w50"]["ci95"], e["W"]["value"], *e["W"]["ci95"]))
    return r, np.array(rows, float)

def fig2():
    r, b = baseline_series()
    t0 = b[:, 0]
    fig, axs = plt.subplots(2, 1, figsize=(3.12, 4.4), sharex=True, gridspec_kw={"hspace": 0.48})
    ax = axs[0]
    tt = np.logspace(3.85, 7.15, 120)
    ax.plot(tt, [ell_star(t) for t in tt], color=DARK, lw=1.0)
    ax.errorbar(t0, b[:, 1], yerr=[b[:, 1] - b[:, 2], b[:, 3] - b[:, 1]], fmt="o", color=BLUE, ms=4.5, lw=0.8, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(350, 3.5e5)
    ax.set_ylabel("half-success\npulse length $\\ell_{50}$")
    ax.annotate("mass balance at share $y$\n(no fitted parameter)", xy=(1.0e5, ell_star(1.0e5) * 1.06), xytext=(8.0e3, 1.9e5), fontsize=SMALL, color=DARK, ha="left", va="top", linespacing=1.05, arrowprops=dict(arrowstyle="-", color=DARK, lw=0.6, shrinkA=1, shrinkB=1))
    ax.text(1.6e6, 1.25e4, "measured", fontsize=SMALL, color=BLUE, ha="left", va="top")
    ax.set_title("Pulse needed to nucleate a switch\ngrows sublinearly with age")
    letter(ax, "a", dx=-0.30, dy=1.06)
    ax = axs[1]
    ax.axhline(Y12, color=DARK, lw=1.0, ls=(0, (4, 2)))
    ax.errorbar(t0, b[:, 4], yerr=[b[:, 4] - b[:, 5], b[:, 6] - b[:, 4]], fmt="o", color=BLUE, ms=4.5, lw=0.8, zorder=3)
    ax.set_ylim(0.705, 0.75); ax.set_yticks([0.71, 0.72, 0.73, 0.74])
    ax.set_xlabel(r"age $t_0$ at the pulse"); ax.set_ylabel("share of memory\nweight in pulse, $w_{50}$")
    ax.set_xticks([1e4, 1e5, 1e6, 1e7]); ax.set_xlim(6.5e3, 1.6e7)
    ax.text(7.5e3, Y12 + 0.0008, "secant threshold $y=0.743$", fontsize=SMALL, color=DARK, va="bottom", ha="left")
    ax.set_title("Its share of the memory weight rises\ntoward the secant threshold")
    letter(ax, "b", dx=-0.30, dy=1.06)
    save(fig, "fig2_nucleation_age")
    sl = [(s["times"], round(s["value"], 4)) for s in r["baseline_slopes"]]
    return {"ages": t0.tolist(), "ell50": b[:, 1].tolist(), "w50": b[:, 4].tolist(), "local_slopes": sl,
            "ell50_over_star": [round(v / ell_star(t), 3) for t, v in zip(t0, b[:, 1])]}

# =====================================================================
# Figure 3: drift geometry versus noise (unlimited-history model)
# =====================================================================
def fig3():
    r = json.loads(src("nucleation/comparison/results.json").read_text())
    md = json.loads(src("nucleation/drift/model_design.json").read_text())["E3"]
    p3 = json.loads(src("nucleation/drift/single_minimum_results.json").read_text())
    prim = r["primary"]
    def f_s(m):
        s, xc, sb = m["s"], m["xc"], m["sigma_b"]
        return lambda x: f_asym(x) + s * (f_asym(x) - x) * np.exp(-(x - xc) ** 2 / (2 * sb ** 2))
    order = ["s_pos", "baseline", "s_neg_single", "s_neg"]
    ramp = {"s_pos": "#9ECAE1", "baseline": BLUE, "s_neg_single": "#08519C", "s_neg": "#08306B"}
    ys = {k: md[k]["y"] for k in order}
    for k in order:  # independent recomputation of each secant minimum
        _, yk = secant_min(f_s(md[k]), J1, JU, J2)
        assert abs(yk - ys[k]) < 2e-6, (k, yk, ys[k])
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.78})
    # (a) secant ratio
    ax = axs[0]
    x = np.linspace(JU + 0.12, J2 - 0.02, 1200)
    for k in order:
        f = f_s(md[k]); ax.plot(x, (x - J1) / (f(x) - J1), color=ramp[k])
        ax.plot([md[k]["mc"]], [ys[k]], "o", color=ramp[k], ms=4)
    ax.set_ylim(0.62, 1.02); ax.set_xlim(0, J2 + 0.05)
    ax.set_xlabel(r"target field $x$"); ax.set_ylabel("required memory share")
    ax.text(1.2, 0.648, "minimum = $y$", fontsize=SMALL, color=META, ha="left", va="center")
    ax.set_title("Same fixed points,\nfour drift shapes")
    letter(ax, "a", dx=-0.42)
    # (b) threshold share at t0 = 1e6 against y
    ax = axs[1]
    T = "1000000"
    w = {"baseline": r["baseline"][T]["endpoints"][prim]["w50"],
         "s_pos": r["blocks"]["E3"]["series"]["s_pos"][T]["endpoints"][prim]["w50"],
         "s_neg": r["blocks"]["E3"]["series"]["s_neg"][T]["endpoints"][prim]["w50"]}
    c3 = [c for c in p3["cells"] if c["t0"] == 1000000][0]["results"]["strict"]["endpoints"]
    w["s_neg_single"] = c3[prim]["w50"]
    late = r["blocks"]["E3"]["endpoint_refinement"]["series"][T]["endpoints"]["mc100"]["w50"]
    lim = (0.64, 0.88)
    ax.plot(lim, lim, color="#BBBBBB", lw=0.8)
    for k in order:
        v = w[k]; ax.errorbar([ys[k]], [v["value"]], yerr=[[v["value"] - v["ci95"][0]], [v["ci95"][1] - v["value"]]], fmt="o", color=ramp[k], ms=5, lw=0.8, zorder=3)
    ax.plot([ys["s_neg"]], [late["value"]], "o", mfc="white", mec=ramp["s_neg"], ms=5, mew=1.0, zorder=3)
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xticks([0.7, 0.8]); ax.set_yticks([0.65, 0.7, 0.75, 0.8, 0.85])
    ax.set_xlabel(r"secant exponent $y$"); ax.set_ylabel(r"measured share $w_{50}$")
    ax.text(0.655, 0.69, "$w_{50}=y$", fontsize=SMALL, color="#999999", ha="left", va="bottom")
    ax.text(ys["s_neg"] + 0.012, late["value"], "later\nreadout", fontsize=TICK, color=ramp["s_neg"], ha="left", va="center", linespacing=0.95)
    ax.text(0.87, 0.655, "age $10^6$", fontsize=TICK, color=META, ha="right", va="bottom")
    ax.set_title("Measured shares\nare ordered by $y$")
    letter(ax, "b", dx=-0.42)
    # (c,d) fixed drift, three total jump rates
    e2 = r["blocks"]["E2"]["series"]
    noise = [("$a_0$", {t: r["baseline"][t]["endpoints"][prim] for t in r["baseline"] if int(t) <= 10 ** 6}, "#A1D99B"),
             ("$a=4$", {t: e2["a_const4"][t]["endpoints"][prim] for t in e2["a_const4"]}, "#41AB5D"),
             ("$1.5\\,a_0$", {t: e2["a1p5"][t]["endpoints"][prim] for t in e2["a1p5"]}, "#005A32")]
    for ax, key, ylab, ttl, let in ((axs[2], "w50", r"measured share $w_{50}$", "Jump rate barely\nmoves the share", "c"),
                                    (axs[3], "W", r"transition log-width $W$", "but changes the\ntransition width", "d")):
        for lab, cells, col in noise:
            ts = sorted(cells, key=int)
            v = np.array([cells[t][key]["value"] for t in ts]); lo = np.array([cells[t][key]["ci95"][0] for t in ts]); hi = np.array([cells[t][key]["ci95"][1] for t in ts])
            ax.errorbar([int(t) for t in ts], v, yerr=[v - lo, hi - v], fmt="o-", color=col, ms=3.8, lw=1.0, label=lab)
        ax.set_xscale("log"); ax.set_xticks([1e4, 1e5, 1e6]); ax.set_xlim(6e3, 1.7e6)
        ax.set_xlabel(r"age $t_0$"); ax.set_ylabel(ylab); ax.set_title(ttl); letter(ax, let, dx=-0.42)
    axs[2].set_ylim(0.64, 0.88); axs[2].set_yticks([0.65, 0.7, 0.75, 0.8, 0.85])
    axs[2].axhline(Y12, color=META, lw=0.7, ls=(0, (3, 2)))
    axs[2].text(1.5e6, Y12 + 0.004, "$y$", fontsize=SMALL, color=META, va="bottom", ha="right")
    axs[3].set_ylim(0, None)
    axs[2].legend(title="total jump rate", title_fontsize=SMALL, loc="upper left", bbox_to_anchor=(0.02, 0.82), handlelength=1.4, borderaxespad=0.0, labelspacing=0.2, ncol=1)
    save(fig, "fig3_geometry_vs_noise")
    out = {k: {"y": round(ys[k], 5), "w50_1e6": round(w[k]["value"], 5)} for k in order}
    out["s_neg"]["w50_1e6_later_readout"] = round(late["value"], 5)
    out["noise_w50"] = {lab: {t: round(c[t]["w50"]["value"], 5) for t in sorted(c, key=int)} for lab, c, _ in noise}
    out["noise_W"] = {lab: {t: round(c[t]["W"]["value"], 4) for t in sorted(c, key=int)} for lab, c, _ in noise}
    return out

# =====================================================================
# Figure 4: finite windows at the original rates (symmetric benchmark)
# =====================================================================
def fig4():
    def stationary(name, drop):
        rows = [x for x in csv.DictReader(src(f"windows/stationary/tables/{name}.csv").open()) if x["label"] == "r25_w6" and float(x["M"]) not in drop]
        a = np.array([(float(x["M"]), float(x["tau"]), float(x["boot_lo"]), float(x["boot_hi"]), float(x["n"])) for x in rows])
        return a[np.argsort(a[:, 0])]
    rec = stationary("recip_sym", {80.0}); eq = stationary("equal_sym", {48.0})
    prep = [x for x in csv.DictReader(src("windows/prepared/tables/prepared_stationary.csv").open()) if x["series"] == "sym"]
    def prepared(kern):
        a = np.array([(float(x["M"]), float(x["prepared_direct_tau"]), float(x["prepared_direct_se"]), float(x["direct_exits"]), float(x["z_prepared_vs_stationary"])) for x in prep if x["kernel"] == kern])
        return a[np.argsort(a[:, 0])]
    prec, peq = prepared("recip"), prepared("equal")
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for st, pr, col in ((rec, prec, BLUE), (eq, peq, DARK)):
        ax.plot(st[:, 0], st[:, 1], "-", color=col, lw=0.8, alpha=0.6, zorder=1)
        ax.errorbar(st[:, 0], st[:, 1], yerr=[st[:, 1] - st[:, 2], st[:, 3] - st[:, 1]], fmt="o", mfc="white", mec=col, ecolor=col, ms=6.5, mew=1.0, lw=0.8, zorder=2)
        ax.errorbar(pr[:, 0], pr[:, 1], yerr=1.96 * pr[:, 2], fmt="+", color=col, ms=7.5, mew=1.3, lw=0.8, zorder=3)
    ax.set_yscale("log"); ax.set_xlim(0, 60); ax.set_ylim(30, 2e8)
    ax.set_xlabel(r"memory depth $M$"); ax.set_ylabel("mean time to switch phase")
    ax.text(57, rec[-1, 1] * 0.45, "reciprocal\nwindow", color=BLUE, fontsize=BASE, ha="right", va="top", linespacing=0.95)
    ax.text(18.5, 2.0e6, "equal-weight\nwindow", color=DARK, fontsize=BASE, ha="right", va="center", linespacing=0.95)
    ax.plot([], [], "o", mfc="white", mec=META, ms=6.5, mew=1.0, label="stationary run")
    ax.plot([], [], "+", color=META, ms=7.5, mew=1.3, label="prepared start")
    ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    ax.set_title("Switching time grows faster with depth\nfor the equal-weight window")
    save(fig, "fig4_finite_windows")
    return {"stationary_recip_M": rec[:, 0].tolist(), "stationary_equal_M": eq[:, 0].tolist(),
            "prepared_recip_M": prec[:, 0].tolist(), "prepared_equal_M": peq[:, 0].tolist(),
            "min_exits_stationary": [float(rec[:, 4].min()), float(eq[:, 4].min())],
            "min_exits_prepared": [float(prec[:, 3].min()), float(peq[:, 3].min())],
            "max_abs_z_prepared_vs_stationary": float(max(np.abs(prec[:, 4]).max(), np.abs(peq[:, 4]).max()))}

# =====================================================================
# End Matter figure: three prescribed-event costs before the window fills
# =====================================================================
def figEM():
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    z = np.linspace(0, 1, 400)
    ax.plot(z, np.minimum(z, Y12), color=BLUE, lw=1.6)
    ax.plot([0, Y12], [Y12, Y12], color=META, lw=0.7, ls=(0, (3, 2)))
    ax.plot([Y12, Y12], [0, Y12], color=META, lw=0.7, ls=(0, (3, 2)))
    ax.plot([0], [0], "o", color=DARK, ms=5, clip_on=False, zorder=4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, Y12, 1]); ax.set_xticklabels(["0", "0.5", "$y$", "1"])
    ax.set_yticks([0, 0.5, Y12, 1]); ax.set_yticklabels(["0", "0.5", "$y$", "1"])
    ax.set_xlabel("residence window exponent $z$\n(window length $T^{z}$)")
    ax.set_ylabel(r"cost exponent in age $T$")
    ax.text(0.04, 0.69, "residence below $m_c$:\n$\\min(z,\\,y)$", color=BLUE, fontsize=SMALL, ha="left", va="top", linespacing=1.05)
    ax.text(0.99, Y12 + 0.03, "prescribed switch: $T^{\\,y+o(1)}$", color=BLUE, fontsize=SMALL, ha="right", va="bottom")
    ax.annotate("brief crossing:\n$\\propto\\log T\\,\\log\\log T$", xy=(0.012, 0.004), xytext=(0.20, 0.17), color=DARK, fontsize=SMALL, ha="left", va="top", linespacing=1.05, arrowprops=dict(arrowstyle="-", color=DARK, lw=0.6, shrinkA=2, shrinkB=3))
    ax.set_title("Before the window fills: three\nprescribed-event costs")
    save(fig, "figEM_three_costs")

if __name__ == "__main__":
    fig1(); n2 = fig2(); n3 = fig3(); n4 = fig4(); figEM()
    notes = {"model": {"j1": J1, "ju": JU, "j2": J2, "mc_1to2": MC12, "y_1to2": Y12, "mc_2to1": MC21, "y_2to1": Y21, "y_sym": YSYM},
             "fig2": n2, "fig3": n3, "fig4": n4, "inputs_sha256": USED}
    (HERE / "generated" / "figure_numbers.json").write_text(json.dumps(notes, indent=1))
    print(json.dumps({k: notes[k] for k in ("fig2", "fig3", "fig4")}, indent=1)[:3800])
