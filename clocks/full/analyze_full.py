import csv
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
N_BOOT = 4000
BOOT_SEED = 920261209
THREADS = 8
ESCAPES = {
    "occ_alpha06": "esc_occ06",
    "occ_alpha08": "esc_occ08",
    "smooth_hysteresis": "esc_smooth",
}
HITS = {
    "ju": "hit_ju",
    "mid_j2": "hit_mid_j2",
    "b": "hit_b",
}


def write_csv(name, rows, fields=None):
    if not rows:
        return
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_records(cell):
    path = ROOT / "paths" / (
        f"{cell['kernel']}_{cell['model']}_M{cell['M']}.jsonl"
    )
    if not path.exists():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def km_summary(values, censored, horizon):
    values = np.asarray(values, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    order = np.argsort(values, kind="stable")
    values = values[order]
    censored = censored[order]
    survival = 1.0
    area = 0.0
    previous = 0.0
    quantiles = {0.25: None, 0.5: None, 0.75: None}
    index = 0
    while index < len(values):
        current = values[index]
        area += survival * (current - previous)
        stop = index
        while stop < len(values) and values[stop] == current:
            stop += 1
        risk = len(values) - index
        events = int(np.count_nonzero(~censored[index:stop]))
        if events:
            survival *= 1 - events / risk
            for q in quantiles:
                if quantiles[q] is None and survival <= 1 - q:
                    quantiles[q] = float(current)
        previous = current
        index = stop
    area += survival * max(0.0, horizon - previous)
    return area, quantiles


def bootstrap_km(values, censored, horizon, seed):
    rng = np.random.default_rng(seed)
    n = len(values)
    estimates = np.full((N_BOOT, 4), np.nan)
    for b in range(N_BOOT):
        sample = rng.integers(0, n, n)
        mean, q = km_summary(np.asarray(values)[sample], np.asarray(censored)[sample], horizon)
        estimates[b] = [
            mean,
            np.nan if q[0.25] is None else q[0.25],
            np.nan if q[0.5] is None else q[0.5],
            np.nan if q[0.75] is None else q[0.75],
        ]
    intervals = []
    for column in range(4):
        x = estimates[:, column]
        x = x[np.isfinite(x)]
        intervals.append(np.quantile(x, [.025, .975]).tolist() if len(x) else ["", ""])
    return intervals


def grouped_bootstrap_ratio(numerator, denominator, seed):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOT):
        sample = rng.integers(0, len(numerator), len(numerator))
        den = denominator[sample].sum()
        if den:
            draws.append(numerator[sample].sum() / den)
    return np.quantile(draws, [.025, .975]).tolist() if draws else ["", ""]


def bootstrap_mean_ci(values, seed):
    if not values:
        return ["", ""]
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, (N_BOOT, len(values)), replace=True).mean(axis=1)
    return np.quantile(draws, [.025, .975]).tolist()


def first_event_before_or_censor(record, field):
    value = float(record[field])
    return value if value >= 0 else float(record["observation_end_elapsed"])


def summarize_cell(cell, records, seed_index):
    observed = [r for r in records if r.get("prepared") and "observation_end_elapsed" in r]
    h = float(cell["H"])
    summaries = []
    for metric_index, (name, field) in enumerate((*HITS.items(), *ESCAPES.items())):
        events = [float(r[field]) >= 0 for r in observed]
        times = [float(r[field]) if event else float(r["observation_end_elapsed"])
                 for r, event in zip(observed, events)]
        mean, quantiles = km_summary(times, [not event for event in events], h)
        intervals = bootstrap_km(
            times, [not event for event in events], h,
            BOOT_SEED + seed_index * 100 + metric_index,
        )
        summaries.append({
            "metric": name,
            "count_observed": sum(events),
            "count_right_censored": len(events) - sum(events),
            "restricted_mean_to_H": mean,
            "mean_ci95_low": intervals[0][0],
            "mean_ci95_high": intervals[0][1],
            "q25": quantiles[0.25],
            "q25_ci95_low": intervals[1][0],
            "q25_ci95_high": intervals[1][1],
            "median": quantiles[0.5],
            "median_ci95_low": intervals[2][0],
            "median_ci95_high": intervals[2][1],
            "q75": quantiles[0.75],
            "q75_ci95_low": intervals[3][0],
            "q75_ci95_high": intervals[3][1],
            "H": h,
        })

    ratio_summaries, ratio_paths = [], []
    for escape_index, (escape_name, escape_field) in enumerate(ESCAPES.items()):
        values, hit_zero = [], 0
        for record in observed:
            hit = float(record["hit_ju"])
            escape = float(record[escape_field])
            if hit == 0:
                hit_zero += 1
            if hit > 0 and escape >= 0:
                value = escape / hit
                values.append(value)
                ratio_paths.append({
                    "kernel": cell["kernel"], "model": cell["model"], "M": cell["M"],
                    "seed": record["seed"], "escape": escape_name,
                    "hit_ju": hit, "escape_time": escape, "ratio": value,
                })
        if values:
            q25, median, q75 = np.quantile(values, [.25, .5, .75])
            rng = np.random.default_rng(BOOT_SEED + seed_index * 31 + escape_index)
            draws = rng.choice(np.asarray(values), (N_BOOT, len(values)), replace=True).mean(axis=1)
            mean_ci = np.quantile(draws, [.025, .975])
        else:
            q25 = median = q75 = None
            mean_ci = ["", ""]
        ratio_summaries.append({
            "escape": escape_name,
            "complete_ratio_pairs": len(values),
            "hit_ju_zero_count": hit_zero,
            "ratio_mean": float(np.mean(values)) if values else None,
            "ratio_mean_ci95_low": mean_ci[0],
            "ratio_mean_ci95_high": mean_ci[1],
            "ratio_q25": float(q25) if values else None,
            "ratio_median": float(median) if values else None,
            "ratio_q75": float(q75) if values else None,
            "ratio_values": json.dumps(values, separators=(",", ":")),
        })

    count_rows = []
    episode_rows = []
    probability_summaries = []
    for record in observed:
        count_row = {
            "kernel": cell["kernel"], "model": cell["model"], "M": cell["M"],
            "seed": record["seed"], "run_status": record["run_status"],
            "observation_end_elapsed": record["observation_end_elapsed"],
            "instantaneous_above_ju_at_start": record["instantaneous_above_ju_at_start"],
        }
        for escape_name, escape_field in ESCAPES.items():
            escape_time = float(record[escape_field])
            stop = escape_time if escape_time >= 0 else float(record["observation_end_elapsed"])
            count_row[f"completed_excursions_before_{escape_name}"] = sum(
                bool(closed) and float(end) <= stop
                for end, closed in zip(record["episode_ends"], record["episode_closed"])
            )
        count_rows.append(count_row)

    for escape_name, escape_field, indicator_field in (
        ("smooth_hysteresis", "esc_smooth", "episode_post_M_smooth"),
        ("occ_alpha08", "esc_occ08", "episode_post_M_occ08"),
    ):
        successes_by_path = []
        eligible_by_path = []
        for record in observed:
            escape = float(record[escape_field])
            stop = escape if escape >= 0 else float(record["observation_end_elapsed"])
            eligible = [
                index for index, start in enumerate(record["episode_starts"])
                if float(start) <= stop
            ]
            outcomes = [bool(record[indicator_field][index]) for index in eligible]
            eligible_by_path.append(len(eligible))
            successes_by_path.append(sum(outcomes))
            for index, start in enumerate(record["episode_starts"]):
                if float(start) > stop:
                    continue
                episode_rows.append({
                    "kernel": cell["kernel"], "model": cell["model"], "M": cell["M"],
                    "seed": record["seed"], "escape": escape_name, "episode": index,
                    "start": start,
                    "duration": record["episode_durations"][index],
                    "peak": record["episode_peaks"][index],
                    "closed": record["episode_closed"][index],
                    "switch_within_M": record[indicator_field][index],
                    "escape_time": escape if escape >= 0 else "",
                    "escape_censored": escape < 0,
                })
        eligible_total = sum(eligible_by_path)
        success_total = sum(successes_by_path)
        ci = grouped_bootstrap_ratio(
            successes_by_path, eligible_by_path,
            BOOT_SEED + seed_index * 97 + (1 if escape_name == "smooth_hysteresis" else 2),
        ) if eligible_total else ["", ""]
        probability_summaries.append({
            "escape": escape_name,
            "eligible_excursions": eligible_total,
            "switches_within_M": success_total,
            "proportion_within_M": success_total / eligible_total if eligible_total else "",
            "bootstrap_ci95_low": ci[0],
            "bootstrap_ci95_high": ci[1],
            "trajectory_count": len(observed),
        })

    return observed, summaries, ratio_summaries, ratio_paths, count_rows, episode_rows, probability_summaries


def main():
    config = json.loads((ROOT / "grid_config.json").read_text())
    state = json.loads((ROOT / "run_state.json").read_text())
    metric_rows = []
    ratio_summary_rows = []
    ratio_path_rows = []
    excursion_count_rows = []
    crossing_count_summaries = []
    episode_rows = []
    within_m_rows = []
    first_excursion_delay_rows = []
    cell_summary_rows = []
    by_key = {}

    for seed_index, cell in enumerate(config["cells"]):
        key = f"{cell['kernel']}_{cell['model']}_M{cell['M']}"
        cstate = state["cell_state"].get(key, {})
        records = read_records(cell)
        if cell["status"] != "ready":
            cell_summary_rows.append({
                **{k: cell.get(k) for k in ("kernel", "model", "M", "status", "reason")},
                "target_replicates": "", "observed_paths": 0,
                "completed_paths": 0, "H_censored_paths": 0,
                "wall_interrupted_paths": 0, "prep_interrupted_paths": 0,
            })
            continue

        details = summarize_cell(cell, records, seed_index)
        (observed, summaries, ratio_summaries, ratio_paths, counts,
         episodes, within_m) = details
        by_key[key] = {row["metric"]: row for row in summaries}
        metric_rows.extend({
            "kernel": cell["kernel"], "model": cell["model"], "M": cell["M"],
            **row,
        } for row in summaries)
        ratio_summary_rows.extend({
            "kernel": cell["kernel"], "model": cell["model"], "M": cell["M"],
            **row,
        } for row in ratio_summaries)
        ratio_path_rows.extend(ratio_paths)
        excursion_count_rows.extend(counts)
        episode_rows.extend(episodes)
        within_m_rows.extend({
            "kernel": cell["kernel"], "model": cell["model"], "M": cell["M"],
            **row,
        } for row in within_m)
        for escape_name in ESCAPES:
            values = [
                row[f"completed_excursions_before_{escape_name}"]
                for row in counts
            ]
            ci = grouped_bootstrap_ratio(
                values, [1] * len(values),
                BOOT_SEED + seed_index * 131 + list(ESCAPES).index(escape_name),
            ) if values else ["", ""]
            crossing_count_summaries.append({
                "kernel": cell["kernel"], "model": cell["model"], "M": cell["M"],
                "escape": escape_name, "paths": len(values),
                "mean_completed_excursions": float(np.mean(values)) if values else "",
                "mean_bootstrap_ci95_low": ci[0],
                "mean_bootstrap_ci95_high": ci[1],
                "median": float(np.median(values)) if values else "",
                "q25": float(np.quantile(values, .25)) if values else "",
                "q75": float(np.quantile(values, .75)) if values else "",
                "counts_by_path": json.dumps(values, separators=(",", ":")),
            })
        for escape_name, escape_field in ESCAPES.items():
            delays = []
            for record in observed:
                if not record["episode_starts"] or float(record[escape_field]) < 0:
                    continue
                delay = float(record[escape_field]) - float(record["episode_starts"][0])
                if delay >= 0:
                    delays.append(delay)
            ci = bootstrap_mean_ci(
                delays, BOOT_SEED + seed_index * 149 + list(ESCAPES).index(escape_name)
            ) if delays else ["", ""]
            first_excursion_delay_rows.append({
                "kernel": cell["kernel"], "model": cell["model"], "M": cell["M"],
                "escape": escape_name, "complete_pairs": len(delays),
                "mean": float(np.mean(delays)) if delays else "",
                "mean_bootstrap_ci95_low": ci[0],
                "mean_bootstrap_ci95_high": ci[1],
                "median": float(np.median(delays)) if delays else "",
                "q25": float(np.quantile(delays, .25)) if delays else "",
                "q75": float(np.quantile(delays, .75)) if delays else "",
                "delays_by_path": json.dumps(delays, separators=(",", ":")),
            })

        completed = [r for r in records if r.get("completed")]
        cell_summary_rows.append({
            "kernel": cell["kernel"], "model": cell["model"], "M": cell["M"],
            "status": cstate.get("status", "no_run"),
            "H": cell["H"],
            "source_mean_switch_time_for_H": cell["H_source_mean_switch_time"],
            "pilot_mean_single_path_wall_seconds": cstate.get("pilot_mean_single_path_wall_seconds"),
            "threads_per_cell": THREADS,
            "aggregate_B_thread_seconds": cstate.get("cell_aggregate_budget_seconds"),
            "target_replicates": cstate.get("target_replicates"),
            "observed_paths": len(observed),
            "completed_paths": len(completed),
            "H_censored_paths": sum(
                r.get("prepared") and r.get("reached_H") for r in records
            ),
            "wall_interrupted_paths": sum(
                r.get("run_status") == "cell_wall_budget_interrupted" for r in records
            ),
            "prep_interrupted_paths": sum(
                r.get("run_status") == "interrupted_preparation" for r in records
            ),
            "cell_wall_used_seconds": cstate.get("cell_wall_used_seconds", 0),
            "rep_seed_min": min((r["seed"] for r in records), default=""),
            "rep_seed_max": max((r["seed"] for r in records), default=""),
            "above_ju_at_start_count": sum(
                bool(r["instantaneous_above_ju_at_start"]) for r in observed
            ),
            "above_ju_at_start_fraction": (
                sum(bool(r["instantaneous_above_ju_at_start"]) for r in observed) / len(observed)
                if observed else ""
            ),
        })

    write_csv("cell_summary.csv", cell_summary_rows)
    write_csv("time_summaries.csv", metric_rows)
    write_csv("ratio_summaries.csv", ratio_summary_rows)
    write_csv("ratio_paths.csv", ratio_path_rows)
    write_csv("excursion_counts_by_path.csv", excursion_count_rows)
    write_csv("crossing_count_summaries.csv", crossing_count_summaries)
    write_csv("excursions.csv", episode_rows)
    write_csv("within_M_switch.csv", within_m_rows)
    write_csv("first_excursion_delay.csv", first_excursion_delay_rows)

    totals_by_m = []
    for cell in config["cells"]:
        if cell["status"] != "ready":
            continue
        key = f"{cell['kernel']}_{cell['model']}_M{cell['M']}"
        status = next(row for row in cell_summary_rows
                      if row.get("kernel") == cell["kernel"] and row.get("model") == cell["model"]
                      and int(row.get("M", -1)) == int(cell["M"]))
        ratios = {
            row["escape"]: row for row in ratio_summary_rows
            if row["kernel"] == cell["kernel"] and row["model"] == cell["model"]
            and int(row["M"]) == int(cell["M"])
        }
        counts = [row for row in excursion_count_rows
                  if row["kernel"] == cell["kernel"] and row["model"] == cell["model"]
                  and int(row["M"]) == int(cell["M"])]
        smooth_counts = [row["completed_excursions_before_smooth_hysteresis"] for row in counts]
        occ08_counts = [row["completed_excursions_before_occ_alpha08"] for row in counts]
        occ06_counts = [row["completed_excursions_before_occ_alpha06"] for row in counts]
        probability = next((row for row in within_m_rows
                            if row["kernel"] == cell["kernel"] and row["model"] == cell["model"]
                            and int(row["M"]) == int(cell["M"])
                            and row["escape"] == "smooth_hysteresis"), {})
        occ_probability = next((row for row in within_m_rows
                                if row["kernel"] == cell["kernel"] and row["model"] == cell["model"]
                                and int(row["M"]) == int(cell["M"])
                                and row["escape"] == "occ_alpha08"), {})
        tau_occ = by_key.get(key, {}).get("occ_alpha08", {})
        tau_smooth = by_key.get(key, {}).get("smooth_hysteresis", {})
        ratio_smooth = ratios.get("smooth_hysteresis", {})
        totals_by_m.append({
            "kernel": cell["kernel"], "M": cell["M"], "model": cell["model"],
            "cell_status": status.get("status"),
            "completed_over_target": f"{status.get('completed_paths',0)}/{status.get('target_replicates','')}",
            "H_censored_paths": status.get("H_censored_paths"),
            "wall_interrupted_paths": status.get("wall_interrupted_paths"),
            "tau_hit_ju_median": by_key.get(key, {}).get("ju", {}).get("median"),
            "tau_esc_occ08_RMST": tau_occ.get("restricted_mean_to_H"),
            "tau_esc_smooth_RMST": tau_smooth.get("restricted_mean_to_H"),
            "ratio_smooth_median": ratio_smooth.get("ratio_median"),
            "hit_ju_zero_count": ratio_smooth.get("hit_ju_zero_count"),
            "completed_crossings_before_smooth_mean": float(np.mean(smooth_counts)) if smooth_counts else "",
            "completed_crossings_before_occ08_mean": float(np.mean(occ08_counts)) if occ08_counts else "",
            "completed_crossings_before_occ06_mean": float(np.mean(occ06_counts)) if occ06_counts else "",
            "smooth_switch_within_M": probability.get("proportion_within_M", ""),
            "occ08_switch_within_M": occ_probability.get("proportion_within_M", ""),
            "above_ju_at_start": status.get("above_ju_at_start_count"),
            "above_ju_at_start_fraction": status.get("above_ju_at_start_fraction"),
        })
    write_csv("totals_by_M.csv", totals_by_m)

    cross_rows = []
    for model in ("sym", "asym"):
        recip_cells = [c for c in config["cells"] if c["status"] == "ready"
                       and c["kernel"] == "recip" and c["model"] == model]
        equal_cells = [c for c in config["cells"] if c["status"] == "ready"
                       and c["kernel"] == "equal" and c["model"] == model]
        used_equal = set()
        for rec in sorted(recip_cells, key=lambda cell: cell["H_source_mean_switch_time"]):
            choices = [cell for cell in equal_cells if cell["M"] not in used_equal]
            if not choices:
                cross_rows.append({
                    "model": model, "recip_M": rec["M"],
                    "recip_H_reference": rec["H_source_mean_switch_time"],
                    "equal_M": "", "equal_H_reference": "", "absolute_log_reference_gap": "",
                    "note": "no unused equal-window cell",
                })
                continue
            eq = min(choices, key=lambda cell: abs(
                math.log(cell["H_source_mean_switch_time"] /
                         rec["H_source_mean_switch_time"])
            ))
            used_equal.add(eq["M"])
            cross_rows.append({
                "model": model, "recip_M": rec["M"],
                "recip_H_reference": rec["H_source_mean_switch_time"],
                "equal_M": eq["M"],
                "equal_H_reference": eq["H_source_mean_switch_time"],
                "absolute_log_reference_gap": abs(math.log(
                    eq["H_source_mean_switch_time"] / rec["H_source_mean_switch_time"]
                )),
                "note": "nearest unused equal-window source mean; no interpolation",
            })
        for eq in equal_cells:
            if eq["M"] not in used_equal:
                cross_rows.append({
                    "model": model, "recip_M": "",
                    "recip_H_reference": "", "equal_M": eq["M"],
                    "equal_H_reference": eq["H_source_mean_switch_time"],
                    "absolute_log_reference_gap": "",
                    "note": "unpaired equal-window source mean",
                })
    write_csv("cross_window_by_reference.csv", cross_rows)

    write_report(config, state, cell_summary_rows, metric_rows, ratio_summary_rows,
                 within_m_rows, totals_by_m, cross_rows)


def write_report(config, state, cells, metrics, ratios, within_m, totals, cross_rows):
    runnable = [cell for cell in cells if cell.get("status") != "unavailable_no_stationary_summary"]
    done = sum(cell.get("status") == "completed" for cell in runnable)
    budget_stopped = sum(cell.get("status") == "cell_budget_exhausted" for cell in runnable)
    unavailable = [cell for cell in cells if cell.get("status") == "unavailable_no_stationary_summary"]
    observed = sum(cell.get("observed_paths", 0) for cell in runnable)
    complete = sum(cell.get("completed_paths", 0) for cell in runnable)
    h_censored = sum(cell.get("H_censored_paths", 0) for cell in runnable)
    wall_interrupted = sum(cell.get("wall_interrupted_paths", 0) for cell in runnable)
    prep_interrupted = sum(cell.get("prep_interrupted_paths", 0) for cell in runnable)
    target_below_30 = [
        f"{cell['kernel']}/{cell['model']}/M{cell['M']}"
        for cell in runnable
        if cell.get("target_replicates") is not None and cell["target_replicates"] < 30
    ]
    lines = [
        "# REPORT_AZ",
        "",
        "**Codex 的判断 · 数值。** 本报告记录有限窗轨迹观测；不作为对标度律的检验。",
        "",
        "## 运行与截止",
        "",
        f"全量模拟 UTC 起止：`{state['started_utc']}` 至 `{state.get('stopped_utc','')}`；总墙钟 {state.get('global_elapsed_seconds',0):.1f} s（`run_state.json`）。",
        f"工作线程 {THREADS}；每线程格预算 180 s，折算 B={THREADS*180} 线程秒；全局上限 2400 s（`run_state.json`、`grid_config.json`）。",
        f"有可用截止的格 {len(runnable)}：完成目标格 {done}，格预算耗尽格 {budget_stopped}；不可排定截止的格 {len(unavailable)}（`cell_summary.csv`）。",
        f"记录轨迹 {observed}，有效完成/到 H {complete}；达到 H 的轨迹 {h_censored}，格预算中断 {wall_interrupted}，制备中断 {prep_interrupted}（`cell_summary.csv`、`paths/*.jsonl`）。",
        "最小 M 优先，格顺序和各 H 见 `grid_config.json`、`cell_plan.csv`；H 用 r25_w6 稳态均时，若有制备态 direct tau 则取较大值；每格前 8 次尝试的墙钟均值为 c，N=min(200,floor(1440/c))，前 8 次计入 N。逐格 c、N、实际完成数、seed 范围及墙钟见 `cell_summary.csv`、`run_state.json`、`budget.jsonl`。",
        f"N<30 的目标格：{', '.join(target_below_30) if target_below_30 else '无'}（`cell_summary.csv`）。",
        "",
        "等权窗非对称低到高 M=32 没有可用的 release 平均切换时间汇总行；依任务书的 H 规则无法设置截止，本格未运行。来源及原因见 `cell_plan.csv`。",
        "",
        "## 数值与删失处理",
        "",
        "每条路径逐跳后、窗过期后重算瞬时场。倒数核连续段回落以 32 子区间找首个跨阈值区间，再二分 40 次；峰值是事件点及连续段检查值的最大值，非解析极值。下一事件取候选跳、格点、最早过期和 H 的最小值；过期调度与清除共用 `event.time + M <= t`，相等时刻跳跃/格点并列也检查过期后的场，无已知漏过期事件。实现：`two_clocks_full.cpp`。",
        r"三阈值为 ju、(ju+j2)/2、b=j2-r2；b、r2 与每格 \(j_1,j_u,j_2\) 均逐路径输出。占据时钟沿用最近 M 的半单位核心历史、alpha=.6/.8；平滑滞回为 12 个半单位点。开始计时已在 ju 之上的格内条数和比例在 `cell_summary.csv`，逐路径指示在 `paths/*.jsonl`。",
        "时间均值用 KM 限制均值至 H；H 和更早的格预算中断均按右删失，prep 中断不进入首达时间估计。4000 次轨迹 bootstrap 区间、三个 hit 时间和三个 escape 时间见 `time_summaries.csv`。比值完整配对和 hit=0 条数见 `ratio_summaries.csv`、`ratio_paths.csv`。",
        "切换前闭合越界次数逐轨迹及分布见 `excursion_counts_by_path.csv`、`crossing_count_summaries.csv`。每次越界后 M 内是否发生平滑或 alpha=.8 切换见 `excursions.csv`；比例及轨迹 bootstrap 区间见 `within_M_switch.csv`。首次越界到三种切换时间的差值及汇总见 `paths/*.jsonl`、`first_excursion_delay.csv`。",
        "",
        "## 并排汇总",
        "",
        "两窗逐 M、模型的比值、切换前越界数及 M 内切换比例要点：`totals_by_M.csv`。按 release 中每格用于 H 的 r25_w6 平均切换时间作最近未用格配对（无插值）见 `cross_window_by_reference.csv`；release 均值和来源见 `grid_config.json`。",
        "",
        "等权对称 M=32 首 8 次尝试含 rep=0 的 103.473 s 格墙预算中断；初版 runner 错用 8 条有效轨迹得到 c=28.6328 s、N=50。按任务书以 rep=0–7 八次尝试重算 c=40.0504 s、N=35。rep=8–11 因初版重试仍标为 pilot，保留在原始数据和预算日志并计入总尝试。该格共 29 次尝试，17 条完整、12 条墙预算中断、6 条未启动；预算耗尽，N 未达成。见 `reconciliation.json`、`paths/equal_sym_M32.jsonl`、`cell_summary.csv`、`budget.jsonl`。",
        "其余可运行格达到目标 N；等权非对称 M=32 无可用 release 均时、未运行。全局模拟实际墙钟 478.4 s，未达到 2400 s 上限（`run_state.json`）。",
        "",
        "文件清单（字节数与 SHA-256）：`FILES.tsv`。未绘图；未改 `work/release/`、`work/draft/`、`work/figs/`。",
    ]
    report_path = ROOT / "REPORT_AZ.md"
    report_path.write_text("\n".join(lines) + "\n")
    if len(lines) > 80:
        raise RuntimeError(f"REPORT_AZ.md exceeds 80 lines: {len(lines)}")


if __name__ == "__main__":
    main()
