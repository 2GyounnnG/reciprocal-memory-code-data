"""Summarize committed AY v2 cells and update only the BA report's B section."""

import hashlib
import sqlite3

import numpy as np

from analyze_ba import BOOTSTRAPS, cell_data, endpoints
from plan_ba import HERE, read_json, utc, write_csv, write_json
from run_b_v2 import PLAN, RAW, WALL_LIMIT

BOOTSTRAP_SEED = 1_203_629_012
REPORT = HERE / "REPORT_BA.md"
OLD_B_HEADING = "## B · v2 全量暂停"
B_HEADING = "## B · 方向选择性（AY v2）"
FOLLOWING_HEADING = "## 原始数据与复核"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze():
    plan = read_json(PLAN)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    curves, fits, status, retention = [], [], [], []
    # A normal SQLite open recovers any hot journal after a deadline signal.
    with sqlite3.connect(RAW) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        metadata = dict(db.execute("SELECT key,value FROM provenance"))
        assert metadata["plan_sha256"] == sha256(PLAN)
        assert metadata["ay_sha256"] == plan["ay_sha256"]
        runs = [
            dict(start_utc=start, end_utc=end, wall_seconds=wall, cpu_seconds=cpu)
            for start, end, wall, cpu in db.execute("SELECT * FROM invocations ORDER BY start_utc")
        ]
        stages = [
            dict(cell=key, kind=kind, wall_seconds=wall, cpu_seconds=cpu)
            for key, kind, wall, cpu in db.execute(
                "SELECT cell,kind,sum(wall_seconds),sum(cpu_seconds) FROM batches GROUP BY cell,kind"
            )
        ]
        for cell in plan["cells"]:
            key = cell["id"]
            attempted, kept = db.execute(
                "SELECT count(*),coalesce(sum(kept),0) FROM parents WHERE cell=?", (key,)
            ).fetchone()
            branches = db.execute("SELECT count(*) FROM branches WHERE cell=?", (key,)).fetchone()[0]
            arm_counts = db.execute("""
                SELECT arms.arm, count(branches.arm), sum(success10), sum(success100)
                FROM arms LEFT JOIN branches USING(cell,arm) WHERE arms.cell=?
                GROUP BY arms.arm ORDER BY arms.arm
            """, (key,)).fetchall()
            complete_grid = attempted == cell["attempts"] and kept > 0 and all(
                n == kept for _, n, _, _ in arm_counts
            )
            ready = complete_grid and all(
                sum(0 < hits < kept for hits in counts) >= 5
                and min(counts) < kept/2 < max(counts)
                for counts in zip(*[row[2:] for row in arm_counts])
            )
            if ready:
                points, groups, _, _, totals, fraction = cell_data(db, cell, rng, 0)
                curves.extend(points)
                cell_fits = endpoints(cell, groups, totals, plan)
                assert all(row["w50"] is not None and row["ell50"] is not None for row in cell_fits)
                fits.extend(cell_fits)
                retention.append(fraction)
            elif f"done:{key}" in metadata:
                raise ValueError(f"Completion marker disagrees with the stored results for {key}")
            status.append(dict(cell=key, member=cell["member"], direction=cell["direction"],
                               y=cell["y"], status="complete" if ready else
                               "partial" if attempted else "not_started",
                               attempted_parents=attempted, kept_parents=kept, branches=branches,
                               lengths=len(arm_counts), lengths_complete=sum(
                                   kept > 0 and n == kept for _, n, _, _ in arm_counts
                               )))
        legacy = HERE / "B_raw.sqlite"
        with sqlite3.connect(f"{legacy.as_uri()}?mode=ro", uri=True) as old:
            seed_query = "SELECT seed FROM parents UNION ALL SELECT seed FROM branches"
            assert set(old.execute(seed_query)).isdisjoint(db.execute(seed_query))
    return plan, status, curves, fits, dict(status=status, retention=retention, runs=runs, stages=stages)


def format_result(row):
    return (f'{row["w50"]:.6f} [{row["w50_lo95"]:.6f}, {row["w50_hi95"]:.6f}] '
            f'（{row["denominator_per_length"]} 父路径，{row["mixed_lengths"]} 个混合长度）')


def update_report(plan, status, fits, stats):
    text = REPORT.read_text()
    heading = OLD_B_HEADING if OLD_B_HEADING in text else B_HEADING
    prefix, rest = text.split(heading)
    _, suffix = rest.split(FOLLOWING_HEADING)
    complete = [row for row in status if row["status"] == "complete"]
    unfinished = [row["cell"] for row in status if row["status"] != "complete"]
    start = stats["runs"][0]["start_utc"] if stats["runs"] else plan["start_utc"]
    if stats["runs"]:
        run = stats["runs"][-1]
        timing = f'{start} 至 {run["end_utc"]}，实测墙钟 {run["wall_seconds"]:.2f} 秒'
    else:
        timing = f'于 {start} 启动，触及 {WALL_LIMIT} 秒墙钟上限，最后一批提交时间见原始库'
    if unfinished:
        missing = "未完成：" + "、".join(unfinished) + "。"
    else:
        missing = "14 个单元均完成。"
    lines = [
        B_HEADING, "",
        f'**数值。** {missing} v2 运行 {timing}。输入 `work/{plan["ay_source"]}` '
        f'的 SHA-256 为 `{plan["ay_sha256"]}`。旧版 `B_raw.sqlite` 保留旧文件的 6 个完整单元和部分 `right_3_1_to_2`。以下仅汇总独立种子的 `B_v2_raw.sqlite`。',
        '每单元尝试 192 个父路径。筛选、截止及读出见 `PROTOCOL.md`。每个长度的分母为该单元合格父路径数。'
        r'两读出各自在至少 5 个长度上观察到 \(0<p<1\) 才计为完成。拟合采用 \(\log\ell\) 上的二项逻辑回归。'
        f'区间来自 {BOOTSTRAPS:,} 次整群重抽尝试父路径后对合格分支重拟合的 2.5% 和 97.5% 分位，种子 `{BOOTSTRAP_SEED}`。'
        r'`B_v2_fits.csv` 给出两个读出的 \(\ell_{50}\)、\(w_{50}\) 及有效重抽数。逐长度计数和区间见 `B_v2_curves.csv`。'
        '各单元用 `B_v2_plan.json` 的 `seed_base+300*rep` 作为父种子，分支种子再加臂序号。',
        "",
        r"| 成员 | \(y_{1\to2}\) / \(y_{2\to1}\) | T10 的 \(w_{50}\) [95%区间]，1→2 | T10 的 \(w_{50}\) [95%区间]，2→1 |",
        "|---|---:|---|---|",
    ]
    primary = {row["cell"]: row for row in fits if row["endpoint"] == "T10"}
    cells = {row["id"]: row for row in plan["cells"]}
    for member in dict.fromkeys(row["member"] for row in status):
        forward, reverse = [f"{member}_{direction}" for direction in ("1_to_2", "2_to_1")]
        values = [format_result(primary[key]) if key in primary else "未完成" for key in (forward, reverse)]
        lines.append(f'| {member} | {cells[forward]["y"]:.6f} / {cells[reverse]["y"]:.6f} | {values[0]} | {values[1]} |')
    if not unfinished:
        right_forward = [primary[f"right_{i}_1_to_2"]["w50"] for i in range(1, 5)]
        right_reverse = [primary[f"right_{i}_2_to_1"]["w50"] for i in range(1, 5)]
        left_forward = [primary[f"left_{i}_1_to_2"]["w50"] for i in (1, 2)]
        left_reverse = [primary[f"left_{i}_2_to_1"]["w50"] for i in (1, 2)]
        lines[2] += (
            f"Codex 的数值判断是右支撑族的 1→2、2→1 点估计极差分别为 "
            f"{np.ptp(right_forward):.5f}、{np.ptp(right_reverse):.5f}。"
            f"左支撑两成员的对应差值绝对值分别为 {np.ptp(left_forward):.5f}、{np.ptp(left_reverse):.5f}。"
        )
    lines.append("")
    initial_status = (
        "**状态：A、C 完成；B 的 v2 全量未启动。** 作者保留的 B 总墙钟上限为 40 分钟；"
        "按续跑任务书的完整规格，当前剩余预算不足。停止原因与旧文件部分结果见 B 节。"
    )
    status_line = f"**状态：A、C 完成。B v2 完成 {len(complete)}/14 个单元。**"
    if heading == OLD_B_HEADING:
        assert initial_status in prefix
        prefix = prefix.replace(initial_status, status_line)
    else:
        assert status_line in prefix
    updated = prefix + "\n".join(lines) + "\n" + FOLLOWING_HEADING + suffix
    assert len(updated.splitlines()) <= 80
    assert updated.split("## A ·")[1].split(B_HEADING)[0] == text.split("## A ·")[1].split(heading)[0]
    REPORT.write_text(updated)


def manifest():
    path = HERE / "FILE_MANIFEST.tsv"
    with path.open("w") as handle:
        handle.write("file\tbytes\tsha256\n")
        for item in sorted(HERE.rglob("*")):
            if item.is_file() and item != path:
                handle.write(f"{item.relative_to(HERE)}\t{item.stat().st_size}\t{sha256(item)}\n")
    rows = path.read_text().splitlines()[1:]
    for row in rows:
        name, size, digest = row.split("\t")
        file = HERE / name
        assert file.stat().st_size == int(size) and sha256(file) == digest
    print(f"{len(rows)} files verified in {path.name}", flush=True)


def main():
    started = utc()
    plan, status, curves, fits, stats = analyze()
    outputs = [("B_v2_status.csv", status)]
    if fits:
        outputs.extend([("B_v2_curves.csv", curves), ("B_v2_fits.csv", fits)])
    for name, rows in outputs:
        path = HERE / name
        staged = path.with_suffix(".csv.pending")
        write_csv(staged, rows)
        staged.replace(path)
    stats.update(analysis_start_utc=started, analysis_end_utc=utc(),
                 bootstrap_draws=BOOTSTRAPS, bootstrap_seed=BOOTSTRAP_SEED)
    staged = HERE / "B_v2_stats.json.pending"
    write_json(staged, stats)
    staged.replace(HERE / "B_v2_stats.json")
    update_report(plan, status, fits, stats)
    manifest()


if __name__ == "__main__":
    main()
