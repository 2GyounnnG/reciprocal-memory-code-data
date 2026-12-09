"""Task AI code copied for task AM. Read archived summaries and replot.

No simulator is imported or executed. Random draws only resample archived paths.
Task AM uses the data adapter in am_replot.py.
"""

import time

STARTED = time.monotonic()

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

STARTED_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.integrate import quad
from scipy.stats import chi2


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1]
ROUND10 = ROOT / "stationary"
ROUND8 = ROUND10 / "historical"
LABELS = ("r25_w6", "r40_w6")
SERIES = ("sym", "asym12", "asym21")
TITLES = {
    "sym": "Baseline symmetric, pooled",
    "asym12": "Baseline asymmetric, 1 to 2",
    "asym21": "Baseline asymmetric, 2 to 1",
}
CN = {
    "sym": "基准对称模型合并",
    "asym12": "基准非对称模型 1→2",
    "asym21": "基准非对称模型 2→1",
}
N_BOOT = 20000
BOOT_SEED = 1320261209
COLORS = {"recip": "#16699c", "equal": "#b45123"}
INPUTS = {}

# Task AI §1.5 supplies the decision rule. This operational definition resolves
# its unspecified phrase "first-segment dominated" before computing differences.
# Unreliable endpoints cannot support interpolation used for a decision.
FIRST_FRACTION_THRESHOLD = 0.5
MIN_EXITS = 30
DECISION_RULE = {
    "source": "TASK_AI_neff_replot.md §1.5",
    "first_dominated": "first_S/S > 0.5 OR first_exits/n > 0.5",
    "eligible": "reciprocal cell and both equal-window brackets have n>=30 and are not first-dominated",
    "top_two": "largest two eligible reciprocal N_eff, separately for each alignment",
    "harder": "both marginal 95% difference intervals strictly above zero in all P/S x kappa=0/1 combinations",
    "compatible": "both marginal 95% difference intervals contain zero in all four combinations",
    "otherwise": "不能判定",
    "labels": "judge main and sensitive labels separately; additionally report their joint conclusion",
    "primary_interpolation": "linear log(tau)-kappa*log(M) versus N_eff, between adjacent measured cells",
    "sensitivity_interpolation": "linear log(tau)-kappa*log(M) versus log(N_eff), same brackets",
}


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def read_input(path):
    content = path.read_bytes()
    INPUTS[str(path.relative_to(ROOT))] = {
        "path": str(path.relative_to(ROOT)),
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    return content.decode()


def write_csv(name, rows):
    with (OUT / "tables" / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def covariance(kernel, m, lag):
    """Covariance divided by the frozen total jump rate a."""
    if lag >= m:
        return 0.0
    if kernel == "equal":
        return (m - lag) / m**2
    normalizer = math.log1p(m)**2
    if lag == 0:
        return m / ((1 + m) * normalizer)
    return math.log1p(lag * (m - lag) / (1 + m)) / (lag * normalizer)


def weight(kernel, m, age):
    if not 0 <= age < m:
        return 0.0
    if kernel == "equal":
        return 1 / m
    return 1 / (math.log1p(m) * (1 + age))


def effective_samples(kernel, m):
    lags = np.arange(12) / 2
    multiplicity = np.r_[12, 2 * np.arange(11, 0, -1)]
    covariances = np.array([covariance(kernel, m, h) for h in lags])
    variance_p = covariances[0]
    variance_s = np.dot(multiplicity, covariances) / 144
    numeric = []
    errors = []
    for lag in lags:
        if lag >= m:
            value, error = 0.0, 0.0
        else:
            value, error = quad(
                lambda u: weight(kernel, m, u) * weight(kernel, m, u + lag),
                0, m - lag, epsabs=1e-13, epsrel=2e-12,
            )
        numeric.append(value)
        errors.append(error)
    covariance_quad = np.dot(multiplicity, numeric) / 144
    # Independent quadrature of the full effective kernel. Splitting at every
    # translated support boundary prevents discontinuities hiding between nodes.
    breaks = sorted(set(lags.tolist() + (m + lags).tolist()))

    def squared_effective_kernel(age):
        q = sum(weight(kernel, m, age - shift) for shift in lags) / 12
        return q * q

    full_quad = 0.0
    full_error = 0.0
    for left, right in zip(breaks, breaks[1:]):
        value, error = quad(
            squared_effective_kernel, left, right, epsabs=1e-13, epsrel=2e-12,
        )
        full_quad += value
        full_error += error
    assert math.isclose(variance_s, full_quad, rel_tol=2e-10)
    assert math.isclose(variance_s, covariance_quad, rel_tol=2e-10)
    return dict(
        kernel=kernel, M=m, variance_P_over_a=variance_p,
        variance_S_over_a=variance_s, Neff_P=1 / variance_p,
        Neff_S=1 / variance_s, covariance_quadrature=covariance_quad,
        effective_kernel_quadrature=full_quad,
        relative_error_covariance=abs(covariance_quad / variance_s - 1),
        relative_error_effective_kernel=abs(full_quad / variance_s - 1),
        covariance_quad_error_bound=float(np.dot(multiplicity, errors) / 144),
        effective_kernel_quad_error_bound=full_error,
    )


def interval(draws):
    # Do not silently condition away a zero-exit bootstrap draw.
    assert not np.isnan(draws).any()
    return np.quantile(draws, [.025, .975], method="inverted_cdf")


def load_cells():
    tables = []
    for kernel in ("recip", "equal"):
        for series in SERIES:
            path = ROUND10 / "tables" / f"{kernel}_{series}.csv"
            tables.extend(csv.DictReader(read_input(path).splitlines()))
    groups = {}
    for row in tables:
        model = int(row["series"] == "sym")
        key = row["kernel"], model, int(row["M"])
        groups.setdefault(key, []).append(row)
    cells = {}
    for (kernel, model, m), group in sorted(groups.items()):
        first_row = group[0]
        source = ROUND8 if first_row["source"] == "round8" else ROUND10
        runs = []
        for name in first_row["files"].split(";"):
            runs.extend(json.loads(line) for line in read_input(source / "sims" / name).splitlines())
        assert len({r["seed"] for r in runs}) == len(runs)
        assert len(runs) == int(first_row["paths"])
        spans = np.array([r["span"] for r in runs])
        rng = np.random.default_rng([BOOT_SEED, int(kernel == "equal"), model, m])
        weights = np.empty((N_BOOT, len(runs)), dtype=np.int32)
        for span in np.unique(spans):
            indices = np.flatnonzero(spans == span)
            count = len(indices)
            weights[:, indices] = rng.multinomial(count, np.full(count, 1 / count), N_BOOT)
        for row in group:
            label_index = LABELS.index(row["label"])
            if first_row["source"] == "round8":
                label_index += 4
            records = [run["labels"][label_index] for run in runs]
            directions = [0, 1] if model else [int(row["series"] == "asym21")]
            exits = np.array([r["switches"] for r in records])[:, directions].sum(axis=1)
            exposure = np.array(
                [np.sum(r["half_exposure"], axis=0) for r in records]
            )[:, directions].sum(axis=1)
            first_selected = np.array([r["first_phase"] in directions for r in records])
            first_s = sum(r["first_duration"] for r, selected in zip(records, first_selected) if selected)
            first_exits = sum(
                int(selected and r["switches"][r["first_phase"]] > 0)
                for r, selected in zip(records, first_selected)
            )
            incident_s = sum(sum(r["incident_observed_time"][d] for d in directions) for r in records)
            s, n = float(exposure.sum()), int(exits.sum())
            assert s == float(row["S"]) and n == int(row["n"])
            assert first_s == float(row["first_S"])
            assert first_exits == int(row["first_exits"])
            assert s == first_s + incident_s
            first_s_fraction = first_s / s if s else 0.0
            first_exit_fraction = first_exits / n if n else None
            first_dominated = (
                first_s_fraction > FIRST_FRACTION_THRESHOLD
                or (first_exit_fraction is not None and first_exit_fraction > FIRST_FRACTION_THRESHOLD)
            )
            low_count = n < MIN_EXITS
            boot_s = weights @ exposure
            boot_n = weights @ exits
            with np.errstate(divide="ignore", invalid="ignore"):
                draws = np.log(boot_s / boot_n)
            assert not np.isnan(draws).any()
            log_tau = math.log(s / n) if n else None
            exact_lo = math.log(2 * s / chi2.ppf(.975, 2 * n + 2)) if n else None
            exact_hi = math.log(2 * s / chi2.ppf(.025, 2 * n)) if n else None
            if row["tau"]:
                assert math.isclose(math.exp(log_tau), float(row["tau"]), rel_tol=2e-14)
                assert math.isclose(math.exp(exact_lo), float(row["exact_lo"]), rel_tol=2e-14)
                assert math.isclose(math.exp(exact_hi), float(row["exact_hi"]), rel_tol=2e-14)
            cell = dict(
                kernel=kernel, series=row["series"], label=row["label"], M=m,
                paths=len(runs), S=s, n=n, log_tau=log_tau,
                log_exact_lo=exact_lo, log_exact_hi=exact_hi,
                log_lower_95=math.log(2 * s / chi2.ppf(.95, 2 * n + 2)) if low_count else None,
                first_S=first_s, first_S_fraction=first_s_fraction,
                first_exits=first_exits, first_exit_fraction=first_exit_fraction,
                incident_n=n - first_exits, only_first=(incident_s == 0 and s > 0),
                first_dominated=first_dominated, low_count=low_count,
                eligible=not first_dominated and not low_count,
                flag=("F" if first_dominated else "") + ("L" if low_count else ""),
                boot_zero_exit_fraction=float(np.mean(boot_n == 0)),
                source=row["source"], files=row["files"],
            )
            cells[kernel, row["series"], row["label"], m] = cell, draws
    return cells


def ordered(cells, kernel, series, label):
    return [value for key, value in sorted(cells.items())
            if key[:3] == (kernel, series, label)]


def build_alignments(cells, neff):
    rows = []
    differences = {}
    for series in SERIES:
        for label in LABELS:
            equal = ordered(cells, "equal", series, label)
            for alignment in ("P", "S"):
                xs = np.array([neff["equal", c["M"]][f"Neff_{alignment}"] for c, _ in equal])
                assert np.all(np.diff(xs) > 0)
                for rec, rec_draws in ordered(cells, "recip", series, label):
                    x = neff["recip", rec["M"]][f"Neff_{alignment}"]
                    upper = int(np.searchsorted(xs, x, side="left"))
                    in_range = xs[0] <= x <= xs[-1]
                    left = right = None
                    if in_range:
                        left, right = (upper, upper) if xs[upper] == x else (upper - 1, upper)
                    for method in ("linear_N", "linear_logN"):
                        for kappa in (0, 1):
                            row = dict(
                                alignment=alignment, series=series, label=label,
                                method=method, kappa=kappa, M=rec["M"], Neff=x,
                                rec_log_value=None if rec["log_tau"] is None else rec["log_tau"] - kappa * math.log(rec["M"]),
                                rec_log_exact_lo=None if rec["log_exact_lo"] is None else rec["log_exact_lo"] - kappa * math.log(rec["M"]),
                                rec_log_exact_hi=None if rec["log_exact_hi"] is None else rec["log_exact_hi"] - kappa * math.log(rec["M"]),
                                rec_n=rec["n"], rec_first_fraction=rec["first_S_fraction"],
                                rec_only_first=rec["only_first"], rec_flag=rec["flag"],
                                equal_M_lo=None, equal_M_hi=None,
                                equal_n_lo=None, equal_n_hi=None,
                                equal_flag_lo=None, equal_flag_hi=None,
                                equal_first_fraction_lo=None, equal_first_fraction_hi=None,
                                interpolation_weight=None, equal_interpolated_logM=None,
                                equal_log_value=None, equal_boot_lo=None, equal_boot_hi=None,
                                difference=None, difference_lo=None, difference_hi=None,
                                boot_nonfinite_fraction=None, eligible=False,
                                status="outside_observed_Neff" if not in_range else "pending",
                            )
                            if not in_range:
                                rows.append(row)
                                continue
                            low, low_draws = equal[left]
                            high, high_draws = equal[right]
                            transform = math.log if method == "linear_logN" else float
                            t = 0.0 if left == right else (
                                (transform(x) - transform(xs[left]))
                                / (transform(xs[right]) - transform(xs[left]))
                            )
                            row.update(
                                equal_M_lo=low["M"], equal_M_hi=high["M"],
                                equal_n_lo=low["n"], equal_n_hi=high["n"],
                                equal_flag_lo=low["flag"], equal_flag_hi=high["flag"],
                                equal_first_fraction_lo=low["first_S_fraction"],
                                equal_first_fraction_hi=high["first_S_fraction"],
                                interpolation_weight=t,
                            )
                            if any(c["log_tau"] is None for c in (rec, low, high)):
                                row["status"] = "no_finite_observed_ratio"
                                rows.append(row)
                                continue
                            log_m_equal = (1 - t) * math.log(low["M"]) + t * math.log(high["M"])
                            equal_value = (1 - t) * low["log_tau"] + t * high["log_tau"] - kappa * log_m_equal
                            equal_draws = (
                                (1 - t) * low_draws + t * high_draws - kappa * log_m_equal
                                if left != right else low_draws - kappa * log_m_equal
                            )
                            diff = rec_draws - kappa * math.log(rec["M"]) - equal_draws
                            # Low-count cells are kept as marked diagnostics, including
                            # their zero-exit bootstrap mass. They never enter decisions.
                            elo, ehi = interval(equal_draws)
                            dlo, dhi = interval(diff)
                            eligible = all(c["eligible"] for c in (rec, low, high))
                            row.update(
                                equal_interpolated_logM=log_m_equal,
                                equal_log_value=equal_value, equal_boot_lo=elo, equal_boot_hi=ehi,
                                difference=row["rec_log_value"] - equal_value,
                                difference_lo=dlo, difference_hi=dhi,
                                boot_nonfinite_fraction=float(np.mean(~np.isfinite(diff))),
                                eligible=eligible, status="eligible" if eligible else "flagged_diagnostic",
                            )
                            rows.append(row)
                            differences[alignment, series, label, method, kappa, rec["M"]] = diff
    return rows, differences


def local_slopes(cells, neff):
    rows, trends = [], []
    for kernel in ("recip", "equal"):
        for series in SERIES:
            for label in LABELS:
                values = ordered(cells, kernel, series, label)
                for alignment in ("P", "S"):
                    for kappa in (0, 1):
                        valid_slopes = []
                        for (left, left_draws), (right, right_draws) in zip(values, values[1:]):
                            x0 = neff[kernel, left["M"]][f"Neff_{alignment}"]
                            x1 = neff[kernel, right["M"]][f"Neff_{alignment}"]
                            row = dict(
                                alignment=alignment, kernel=kernel, series=series, label=label,
                                kappa=kappa, M_lo=left["M"], M_hi=right["M"],
                                Neff_mid=(x0 + x1) / 2, slope=None, lo=None, hi=None,
                                n_lo=left["n"], n_hi=right["n"],
                                flag_lo=left["flag"], flag_hi=right["flag"],
                                eligible=left["eligible"] and right["eligible"],
                            )
                            if left["log_tau"] is not None and right["log_tau"] is not None:
                                correction = kappa * math.log(right["M"] / left["M"])
                                draws = (right_draws - left_draws - correction) / (x1 - x0)
                                lo, hi = interval(draws)
                                row.update(
                                    slope=(right["log_tau"] - left["log_tau"] - correction) / (x1 - x0),
                                    lo=lo, hi=hi,
                                )
                                if row["eligible"]:
                                    valid_slopes.append((row, draws))
                            rows.append(row)
                        if len(valid_slopes) >= 2:
                            early, early_draws = valid_slopes[0]
                            late, late_draws = valid_slopes[-1]
                            lo, hi = interval(late_draws - early_draws)
                            trends.append(dict(
                                alignment=alignment, kernel=kernel, series=series, label=label,
                                kappa=kappa, early_M=f'{early["M_lo"]}-{early["M_hi"]}',
                                late_M=f'{late["M_lo"]}-{late["M_hi"]}',
                                early_slope=early["slope"], late_slope=late["slope"],
                                change=late["slope"] - early["slope"], lo=lo, hi=hi,
                                all_eligible_slopes_increasing=all(
                                    a[0]["slope"] < b[0]["slope"]
                                    for a, b in zip(valid_slopes, valid_slopes[1:])
                                ),
                            ))
    return rows, trends


def decisions(alignments):
    details, verdicts = [], []
    for method in ("linear_N", "linear_logN"):
        for series in SERIES:
            for label in LABELS:
                checks = []
                failures = []
                for alignment in ("P", "S"):
                    for kappa in (0, 1):
                        candidates = [
                            r for r in alignments
                            if (r["series"], r["label"], r["method"], r["alignment"], r["kappa"])
                            == (series, label, method, alignment, kappa)
                            and r["eligible"]
                        ]
                        top = sorted(candidates, key=lambda r: r["Neff"])[-2:]
                        above = len(top) == 2 and all(r["difference_lo"] > 0 for r in top)
                        compatible = len(top) == 2 and all(
                            r["difference_lo"] <= 0 <= r["difference_hi"] for r in top
                        )
                        checks.append((above, compatible))
                        if not above:
                            failures.append(f'{alignment}/k{kappa}/M=' + ",".join(str(r["M"]) for r in top))
                        for r in top:
                            details.append(dict(
                                series=series, label=label, method=method,
                                alignment=alignment, kappa=kappa, M=r["M"], Neff=r["Neff"],
                                equal_M_lo=r["equal_M_lo"], equal_M_hi=r["equal_M_hi"],
                                difference=r["difference"], lo=r["difference_lo"], hi=r["difference_hi"],
                                combination_above=above, combination_contains_zero=compatible,
                            ))
                harder = all(a for a, _ in checks)
                compatible = all(b for _, b in checks)
                verdict = "倒数窗在相同有效噪声下更难逃逸" if harder else "与重合相容" if compatible else "不能判定"
                verdicts.append(dict(
                    series=series, label=label, method=method, verdict=verdict,
                    failed_harder_combinations=";".join(failures),
                ))
    return details, verdicts


def style_plot(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.set_xlabel(r"$N_{\rm eff}$")


def draw_point(ax, x, y, lo, hi, color, first, low):
    marker = "s" if first else "o"
    ax.errorbar(
        x, y, yerr=np.array([[y - lo], [hi - y]]), fmt=marker,
        color=color, markerfacecolor="none" if first else color,
        markersize=5, capsize=2, linewidth=.8,
    )
    if low:
        ax.plot(x, y, marker="x", color="black", markersize=7)


def plots(cells, neff, alignments):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 160})
    legend = [
        Line2D([], [], color=COLORS["recip"], marker="o", label="Reciprocal"),
        Line2D([], [], color=COLORS["equal"], marker="o", label="Equal"),
        Line2D([], [], color="gray", marker="s", markerfacecolor="none", linestyle="", label="First-segment dominated"),
        Line2D([], [], color="black", marker="x", linestyle="", label="Fewer than 30 exits"),
        Line2D([], [], color="gray", marker="^", linestyle="", label="One-sided 95% lower bound (zero exits)"),
    ]
    for alignment in ("P", "S"):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
        for i, label in enumerate(LABELS):
            for j, series in enumerate(SERIES):
                ax = axes[i, j]
                for kernel in ("recip", "equal"):
                    values = ordered(cells, kernel, series, label)
                    usable = [c for c, _ in values if c["log_tau"] is not None and not c["low_count"]]
                    ax.plot(
                        [neff[kernel, c["M"]][f"Neff_{alignment}"] for c in usable],
                        [c["log_tau"] for c in usable], color=COLORS[kernel], alpha=.5, linewidth=1,
                    )
                    for cell, _ in values:
                        x = neff[kernel, cell["M"]][f"Neff_{alignment}"]
                        if cell["log_tau"] is None:
                            y = cell["log_lower_95"]
                            ax.plot(x, y, "^", color=COLORS[kernel], markersize=5)
                            ax.plot(x, y, "x", color="black", markersize=7)
                            if cell["first_dominated"]:
                                ax.plot(x, y, "s", markerfacecolor="none", color=COLORS[kernel], markersize=8)
                            ax.annotate("", (x, y + .7), (x, y), arrowprops=dict(arrowstyle="->", color=COLORS[kernel]))
                        else:
                            draw_point(
                                ax, x, cell["log_tau"], cell["log_exact_lo"], cell["log_exact_hi"],
                                COLORS[kernel], cell["first_dominated"], cell["low_count"],
                            )
                        if cell["flag"]:
                            ax.annotate(f'M={cell["M"]} {cell["flag"]}', (x, cell["log_tau"] or cell["log_lower_95"]),
                                        xytext=(3, 7), textcoords="offset points", fontsize=7)
                ax.set_title(f'{TITLES[series]}\n{"Main r=.25" if i == 0 else "Sensitive r=.40"}, w=6')
                ax.set_ylabel(r"$\ln(S/n)$")
                style_plot(ax)
        fig.suptitle(f"{alignment} alignment; frozen-reference variance; count-model 95% intervals", fontsize=12)
        fig.legend(handles=legend, loc="outside lower center", ncol=3, fontsize=8)
        fig.savefig(OUT / "figs" / f"tau_{alignment}.png")
        plt.close(fig)

        fig, axes = plt.subplots(4, 3, figsize=(14, 13), constrained_layout=True)
        for i, label in enumerate(LABELS):
            for kappa in (0, 1):
                for j, series in enumerate(SERIES):
                    ax = axes[2 * i + kappa, j]
                    subset = [
                        r for r in alignments
                        if (r["alignment"], r["series"], r["label"], r["kappa"])
                        == (alignment, series, label, kappa) and r["difference"] is not None
                    ]
                    for method in ("linear_N", "linear_logN"):
                        items = sorted([r for r in subset if r["method"] == method], key=lambda r: r["Neff"])
                        ax.plot(
                            [r["Neff"] for r in items], [r["difference"] for r in items],
                            color="#16699c" if method == "linear_N" else "#b45123",
                            linestyle="-" if method == "linear_N" else "--", linewidth=1,
                        )
                        for r in items:
                            low_count = r["rec_n"] < 30 or r["equal_n_lo"] < 30 or r["equal_n_hi"] < 30
                            first = "F" in (r["rec_flag"] + r["equal_flag_lo"] + r["equal_flag_hi"])
                            draw_point(
                                ax, r["Neff"], r["difference"], r["difference_lo"], r["difference_hi"],
                                "#16699c" if method == "linear_N" else "#b45123", first, low_count,
                            )
                            if not r["eligible"] and method == "linear_N":
                                ax.annotate(f'M={r["M"]}', (r["Neff"], r["difference"]),
                                            xytext=(2, 6), textcoords="offset points", fontsize=7)
                    ax.axhline(0, color="black", linewidth=.7)
                    ax.set_title(f'{TITLES[series]}\n{"Main" if i == 0 else "Sensitive"}, kappa={kappa}')
                    ax.set_ylabel("Reciprocal minus equal")
                    style_plot(ax)
        fig.suptitle(f"{alignment} alignment; path-bootstrap marginal 95% intervals", fontsize=12)
        fig.legend(handles=[
            Line2D([], [], color="#16699c", marker="o", label="Linear in N_eff (primary)"),
            Line2D([], [], color="#b45123", linestyle="--", marker="o", label="Linear in log N_eff"),
            *legend[2:4],
        ], loc="outside lower center", ncol=2, fontsize=8)
        fig.savefig(OUT / "figs" / f"difference_{alignment}.png")
        plt.close(fig)


def fmt(value, digits=3):
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def report(cells, neff, alignments, slopes, trends, details, verdicts):
    lines = [
        "# 有效样本数对齐后的逃逸时间",
        "",
        "**Codex 的判断** · agent 为 OpenCode/Codex，标签 `codex`；模型为 GPT-6.2 Sol Fast（`openai/gpt-6.2-sol-fast`）。",
        "",
        "状态为**数值**，脚本是 `analysis/replot.py`。这是对第八、十轮已有数据的事后重排。随机计算仅为已有路径的自助重抽，未运行或导入模拟程序。它检验冻结参考的典型涨落尺度能否预测逃逸时间；本轮不测指数 $y$。等权窗的线性律在本模型没有推导。",
        "",
        "## 结果",
        "",
        "按任务书 §1 第 5 条，基准对称模型合并、基准非对称模型 1→2、基准非对称模型 2→1，三条序列均为**不能判定**。两种标签、主插值和对数横轴插值给相同的三档结论。",
        "",
        "逐点方差 P 对齐的正差在平滑方差 S 对齐后反向。以主标签、κ=0 为例，基准对称模型最大的两个合格可比格 M=40、56，P 的差值为 +2.100 [2.062,2.140]、+3.431 [3.365,3.499]，S 为 −1.212 [−1.267,−1.157]、−0.549 [−0.638,−0.465]。S 对齐的两点均显示倒数窗更易逃逸。",
        "",
        "基准非对称模型 1→2 在 P、κ=1 的 M=28 处为 −0.186 [−0.297,−0.077]，该组合未满足两点正差；S 的最大合格点是 M=14、20，κ=0,1 都为负差。基准非对称模型 2→1 的 P、κ=0,1 均满足两点正差，S 的最大合格点 M=14、20 均为负差。具体两标签数值及所有受阻组合见 §5。",
        "",
        "三档判据要求 P/S 与 κ=0/1 同时满足指定方向，且未单列“更易逃逸”一档，因此这里使用“不能判定”。各组合的区间同时显示出已分辨的曲线差异，重合条件也未满足。已有数据无法给出对两种有效样本数定义和两种前因子均稳健的“倒数窗更难逃逸”结论。它保留了关于典型涨落尺度不足以单独解释当前逃逸时间的有限尺度证据。",
        "",
        "## 1. 冻结参考、逐点量和平滑量",
        "",
        r"固定常率 $k_\pm$，记 $a=k_++k_-$，跳幅为 $\pm1$。令 $\widetilde J$ 是减去均值漂移的净流，$d\langle\widetilde J\rangle=a\,dt$。归一化核为",
        "",
        r"$$w_R(u)=\frac{\mathbf1_{[0,M)}(u)}{(1+u)\log(1+M)},\qquad w_E(u)=\frac{\mathbf1_{[0,M)}(u)}{M}.$$",
        "",
        r"冻结参考取已充满的平稳窗口。$\Phi_t=\int_{t-M}^{t} w(t-s)\,dJ_s$，定义 $C(h)=\operatorname{Cov}(\Phi_t,\Phi_{t-h})/a=\int_0^{(M-h)_+}w(u)w(u+h)\,du$。$h\ge M$ 时两核均为零。在 $0<h<M$，",
        "",
        r"$$C_R(h)=\frac{\log\!\left[1+h(M-h)/(1+M)\right]}{h\log^2(1+M)},\quad C_R(0)=\frac{M}{(1+M)\log^2(1+M)},\quad C_E(h)=\frac{(M-h)_+}{M^2}.$$",
        "",
        r"因此 $N_{\rm eff}^{P}=1/C(0)$，倒数窗为 $(1+M)\log^2(1+M)/M$，等权窗为 $M$。$a$ 在方差比值中约去。",
        "",
        r"源码 `round10/sims/finite.cpp` 的 136–169 行与第八轮定义一致。实际标签输入为 $Q_t=12^{-1}\sum_{j=0}^{11}\Phi_{t-j/2}$。名义六单位窗的取样点跨度为 5.5，包含当前点且不含左端点。两种标签仅核心半径不同，输入平滑量相同，故其 $N_{\rm eff}^{S}(M)$ 相同。",
        "",
        r"$$\frac{\operatorname{Var}(Q)}a=V_S(M)=\frac{12C(0)+2\sum_{d=1}^{11}(12-d)C(d/2)}{144},\qquad N_{\rm eff}^{S}(M)=1/V_S(M).$$",
        "",
        r"也可写成有效核 $q(v)=12^{-1}\sum_{j=0}^{11}w(v-j/2)$，从而 $V_S=\int_0^{M+5.5}q(v)^2\,dv$。脚本分别积分每个 $C(h)$，并在所有 $j/2$、$M+j/2$ 处分段直接积分 $q^2$，两条数值路线均与闭式核对。积分容差为绝对 $10^{-13}$、相对 $2\times10^{-12}$。这只是冻结常率的参考方差，反馈路径的实际方差没有在本轮估计。",
        "",
    ]
    max_error = max(max(r["relative_error_covariance"], r["relative_error_effective_kernel"]) for r in neff.values())
    lines += [
        f"两条积分路线的最大相对误差为 {max_error:.3g}。完整积分误差和所有窗长见 `tables/neff.csv`。",
        "",
        "| 核 | M | $N^P$ | $N^S$ |",
        "|---|---:|---:|---:|",
    ]
    for row in neff.values():
        lines.append(f'| {"倒数" if row["kernel"] == "recip" else "等权"} | {row["M"]} | {fmt(row["Neff_P"], 5)} | {fmt(row["Neff_S"], 5)} |')
    lines += [
        "",
        "## 2. 暴露、区间、插值和标记",
        "",
        r"逐路径重新加总暴露 $S$ 和退出数 $n$，估计量为 $\widehat\tau=S/n$。基准对称模型先在每条路径合并两个方向，再作路径重抽。全部 96 个核／序列／标签／窗长记录均逐项核对第十轮表的 $S,n,S_{\rm first},n_{\rm first}$，并核对 $S=S_{\rm first}+S_{\rm incident}$。",
        "",
        r"表图的实测格区间是第十轮沿用的 Garwood 计数区间取倒数并取对数，即 $\log[2S/\chi^2_{.975}(2n+2)]$ 至 $\log[2S/\chi^2_{.025}(2n)]$。其“精确”限于常率 Poisson 计数模型；自相关、随机暴露、离稳态偏差不在精确覆盖保证内。$n=0$ 给相同计数模型的一侧 95% 下限。$0<n<30$ 的 $\log(S/n)$ 只作带 L 标记的描述性诊断。",
        "",
        r"主插值仅在紧邻的两个实测等权格间进行。设 $x=N_{\rm eff}$，$t=(x-x_l)/(x_h-x_l)$，$\ell_{\kappa,i}=\log\widehat\tau_i-\kappa\log M_i$，则 $\ell_{\kappa,E}(x)=(1-t)\ell_{\kappa,l}+t\ell_{\kappa,h}$，$\Delta_\kappa=\ell_{\kappa,R}-\ell_{\kappa,E}$。$\kappa=0,1$ 均先对实测端点作前因子扣除再插值。没有外推，也没有跨过无有限比值的邻格寻找更远端点。",
        "",
        r"敏感性插值用 $t_{\log}=(\log x-\log x_l)/(\log x_h-\log x_l)$，即将 $\ell_\kappa$ 对 $\log N_{\rm eff}$ 作线性插值，仍用同一对邻格。其公式和方向保持了端点的单调性。CSV 同时给出插值权重及插值后的 $\log M$，便于核对前因子处理。",
        "",
        f"差值、插值值和局部斜率用 {N_BOOT:,} 次整路径百分位自助区间，按相同观测跨度分层。种子为 NumPy `SeedSequence([{BOOT_SEED}, 等权标志, 对称标志, M])`。同格的两种标签和非对称两方向共享路径权重，两核及不同 M 独立重抽。每次重算 $S^*/n^*$，再作同样插值与相减。分位数采用 `inverted_cdf`，保留零退出重抽产生的无穷值。所有区间为边际 95%，未作多重比较校正；不含插值模型误差或非平稳偏差。",
        "",
        "任务书没有为“首段主导”给数值界。本轮在计算差值前选定可复核的多数定义，首段暴露占比 >1/2 或首段退出占比 >1/2 任一满足即标 F。`only_first` 另指所有该相观测暴露均来自首段。退出少于 30 标 L。涉及 F 或 L 的倒数格、等权插值任一端点均不参与判读。先剔除这些格后，在每种对齐中选择最大的两个可比点；未用其余格替换任务书的四组合要求。该定义与可比点处理是 Codex 的操作性选择，原判据已抄入 `analysis/decision_rule.json`。",
        "",
        "### 不可靠格",
        "",
        "| 核 | 序列 | 标签 | M | n | 首段暴露比例 | 首段退出比例 | 只有首段 | 标记 |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for cell, _ in cells.values():
        if cell["flag"]:
            lines.append(
                f'| {cell["kernel"]} | {CN[cell["series"]]} | {cell["label"]} | {cell["M"]} | {cell["n"]} | '
                f'{fmt(cell["first_S_fraction"])} | {fmt(cell["first_exit_fraction"])} | {cell["only_first"]} | {cell["flag"]} |'
            )
    lines += [
        "",
        "## 3. 对齐表",
        "",
        "以下为主插值。所有倒数格都列出，— 表示没有有限比值或同一有效样本数处无法在相邻有限实测格间插值。表中 F/L 同时覆盖倒数格及等权端点。`tables/cells.csv` 给全部实测格的精确区间、计数和首段标记；`tables/aligned_linear.csv`、`tables/aligned_loglinear.csv` 给两种插值的逐格全精度结果与区间。",
    ]
    for label in LABELS:
        for alignment in ("P", "S"):
            for kappa in (0, 1):
                lines += [
                    "",
                    f"### {label}，{alignment}，κ={kappa}",
                    "",
                    "| 序列 | 倒数 M | $N_{eff}$ | 倒数调整值 [精确区间] | n | 首段标记 | 等权 M 邻格 | 等权插值 [自助区间] | 差值 [95%] | 判读可用 |",
                    "|---|---:|---:|---|---:|---|---|---|---|---|",
                ]
                for r in alignments:
                    if (r["label"], r["alignment"], r["kappa"], r["method"]) != (label, alignment, kappa, "linear_N"):
                        continue
                    rec = f'{fmt(r["rec_log_value"])} [{fmt(r["rec_log_exact_lo"])}, {fmt(r["rec_log_exact_hi"])}]'
                    equal = f'{fmt(r["equal_log_value"])} [{fmt(r["equal_boot_lo"])}, {fmt(r["equal_boot_hi"])}]'
                    diff = f'{fmt(r["difference"])} [{fmt(r["difference_lo"])}, {fmt(r["difference_hi"])}]'
                    brackets = f'{r["equal_M_lo"]}–{r["equal_M_hi"]}' if r["equal_M_lo"] is not None else "—"
                    flags = f'R {r["rec_flag"] or "正常"} / E {r["equal_flag_lo"] or "正常"},{r["equal_flag_hi"] or "正常"}'
                    lines.append(
                        f'| {CN[r["series"]]} | {r["M"]} | {fmt(r["Neff"])} | {rec} | {r["rec_n"]} | {flags} | {brackets} | {equal} | {diff} | {r["eligible"]} |'
                    )
    lines += [
        "",
        "## 4. 局部斜率",
        "",
        r"相邻实测格的差商为 $D_\kappa=[\log\widehat\tau(M_h)-\log\widehat\tau(M_l)-\kappa\log(M_h/M_l)]/[N_{\rm eff}(M_h)-N_{\rm eff}(M_l)]$，自助样本用同一公式。只讨论两端均合格的差商。全体相邻段、两标签和 κ=0,1 的数值及区间见 `tables/slopes.csv`；以下给 κ=0 的完整表。",
        "",
        "| 对齐 | 核 | 序列 | 标签 | M 段 | 差商 [95%] | 可用 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in slopes:
        if r["kappa"] == 0:
            lines.append(
                f'| {r["alignment"]} | {r["kernel"]} | {CN[r["series"]]} | {r["label"]} | {r["M_lo"]}–{r["M_hi"]} | '
                f'{fmt(r["slope"])} [{fmt(r["lo"])}, {fmt(r["hi"])}] | {r["eligible"]} |'
            )
    lines += [
        "",
        "### 合格差商的首末比较",
        "",
        "κ=0、主标签下，P 对齐倒数窗的基准对称模型及基准非对称模型 2→1 的全部合格差商点估计递增，基准非对称模型 1→2 存在中间回落；三条的末减首区间均在零以上。S 对齐时三条倒数序列都出现中间回落，基准对称模型末减首为 +0.100 [0.081,0.118]，基准非对称模型 1→2 为 −0.037 [−0.101,0.021]，2→1 为 +0.040 [0.007,0.075]。敏感标签的 S、2→1 首末差区间包含零。",
        "",
        "κ=0 的等权窗在两种对齐下均呈下降差商，首末差的区间全在零下方；κ=1 的趋势依对齐方式而变，见下表。“大致不变”在任务书没有给容差，本轮列出首末差商之差和区间，不另加通过阈值。首末之差保留了共享实测格的自助相关性。这项描述性比较没有用于修改 §5 的判据。",
        "",
        "| 对齐 | 核 | 序列 | 标签 | κ | 首段 | 末段 | 首末斜率 | 末减首 [95%] | 全部合格点估计递增 |",
        "|---|---|---|---|---:|---|---|---|---|---|",
    ]
    for r in trends:
        lines.append(
            f'| {r["alignment"]} | {r["kernel"]} | {CN[r["series"]]} | {r["label"]} | {r["kappa"]} | '
            f'{r["early_M"]} | {r["late_M"]} | {fmt(r["early_slope"])}→{fmt(r["late_slope"])} | '
            f'{fmt(r["change"])} [{fmt(r["lo"])}, {fmt(r["hi"])}] | {r["all_eligible_slopes_increasing"]} |'
        )
    lines += [
        "",
        "## 5. 依任务书 §1 第 5 条判读",
        "",
        "逐序列、逐标签使用 P/S × κ=0/1 四种组合。四组合中最大的两个合格可比点，其差值区间均严格在零上方，才判“倒数窗在相同有效噪声下更难逃逸”；四组合的两点区间都含零，才判“与重合相容”；其余为“不能判定”。原判据保持不变。主、敏感标签分别给结论，并给两标签共同满足的结果。敏感性插值单独重复同一判据。",
        "",
        "| 序列 | 标签 | 插值 | 三档结论 | 未满足更难逃逸条件的组合及倒数 M |",
        "|---|---|---|---|---|",
    ]
    for r in verdicts:
        lines.append(f'| {CN[r["series"]]} | {r["label"]} | {r["method"]} | {r["verdict"]} | {r["failed_harder_combinations"] or "—"} |')
    lines += [
        "",
        "### 最大两个合格可比点的主插值审计",
        "",
        "| 序列 | 标签 | 对齐 | κ | 倒数 M | $N_{eff}$ | 等权邻格 | 差值 [95%] |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for r in details:
        if r["method"] == "linear_N":
            lines.append(
                f'| {CN[r["series"]]} | {r["label"]} | {r["alignment"]} | {r["kappa"]} | {r["M"]} | {fmt(r["Neff"])} | '
                f'{r["equal_M_lo"]}–{r["equal_M_hi"]} | {fmt(r["difference"])} [{fmt(r["lo"])}, {fmt(r["hi"])}] |'
            )
    lines += [
        "",
        "判据要求的是两点边际区间同时满足指定方向，不能把这一步读成经多重比较校正的全局 95% 检验。两个前因子选择及平滑定义也只覆盖任务书指定的敏感性范围。",
        "",
        "## 6. 图与复现",
        "",
        "![逐点方差对齐](figs/tau_P.png)",
        "",
        "![平滑方差对齐](figs/tau_S.png)",
        "",
        "![逐点方差对齐的差值](figs/difference_P.png)",
        "",
        "![平滑方差对齐的差值](figs/difference_S.png)",
        "",
        "时间图给计数模型的实测格区间；差值图给路径自助区间。空心方块标首段主导，黑叉标退出少于 30；零退出的三角及箭头为一侧下限。图内的 F/L 点仅作诊断展示。",
        "",
        "运行 `OPENBLAS_NUM_THREADS=1 python3 -B work/codex/round13/analysis/replot.py`。脚本仅读取第八、十轮列明的 CSV 和 JSONL，所有输出写到本轮目录；输入字节数与 SHA-256 见 `analysis/input_inventory.csv`。`analysis/runtime.json` 记脚本内部墙钟，外层完整进程计时及保守累计预算见 `analysis/budget.json`。",
        "",
        "本轮独立运行了分析和绘图；没有调用旧分析脚本的入口。原始记录没有独立存下全部完整驻留时长，故本次区间也不补造这些样本。所有模型名称依作者定义。",
    ]
    (OUT / "NEFF_replot.md").write_text("\n".join(lines).replace("；", "。") + "\n")


def main():
    for directory in ("tables", "figs", "analysis"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    (OUT / "analysis/decision_rule.json").write_text(
        json.dumps(DECISION_RULE, ensure_ascii=False, indent=2) + "\n"
    )
    cells = load_cells()
    neff = {}
    for kernel, _, _, m in cells:
        if (kernel, m) not in neff:
            neff[kernel, m] = effective_samples(kernel, m)
    cell_rows = []
    for cell, _ in cells.values():
        cell_rows.append({
            **cell,
            "Neff_P": neff[cell["kernel"], cell["M"]]["Neff_P"],
            "Neff_S": neff[cell["kernel"], cell["M"]]["Neff_S"],
        })
    write_csv("neff", list(neff.values()))
    write_csv("cells", cell_rows)
    alignments, _ = build_alignments(cells, neff)
    for method, name in (("linear_N", "aligned_linear"), ("linear_logN", "aligned_loglinear")):
        write_csv(name, [r for r in alignments if r["method"] == method])
    slopes, trends = local_slopes(cells, neff)
    write_csv("slopes", slopes)
    write_csv("slope_trends", trends)
    details, verdicts = decisions(alignments)
    write_csv("decision_points", details)
    write_csv("verdicts", verdicts)
    plots(cells, neff, alignments)
    report(cells, neff, alignments, slopes, trends, details, verdicts)
    with (OUT / "analysis/input_inventory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(INPUTS.values())
    runtime = dict(
        started_utc=STARTED_UTC, finished_utc=utc(),
        body_wall_seconds=time.monotonic() - STARTED,
        bootstrap_replicates=N_BOOT, seed=BOOT_SEED,
        cells=len(cells), alignment_rows=len(alignments),
        maximum_quadrature_relative_error=max(
            max(r["relative_error_covariance"], r["relative_error_effective_kernel"])
            for r in neff.values()
        ),
        input_files=len(INPUTS),
    )
    (OUT / "analysis/runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print(json.dumps(runtime, indent=2))
    print(json.dumps(verdicts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    from am_replot import main as am_main
    am_main()
