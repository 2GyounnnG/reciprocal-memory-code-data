"""Write the concise BA report and verify the output byte/hash manifest."""

import csv
import hashlib
import json
from pathlib import Path

from plan_ba import HERE, write_csv


def read_csv(name):
    with (HERE / name).open() as handle:
        return list(csv.DictReader(handle))


def save_csv(name, rows):
    path = HERE / name
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def f(value, digits=4):
    return f"{float(value):.{digits}f}"


def make_protocol():
    text = """# BA implementation comparison

`work/release/nucleation/comparison/nucleation.py` `parent_path`, `natural`, and `pulse_path` were reused for all A/B paths; only B adds a compact-support drift dispatcher. Source release files were read-only. A/C kernels use the 32 modes and exact reciprocal normalization in `work/release/nucleation/baseline/initial/validation.json`.

| Item | Released 1→2 protocol | A | B |
|---|---|---|---|
| Parent preparation | Empty history; constant `k±(j1)` to `t0/2`; original feedback to `t0` | Same | Constant `k±(j2)` to `t0/2`; original member feedback to `t0` |
| Tube | Centre `j1`, radius 1; inclusive boundaries | Same | Centre `j2`, radius 1; inclusive boundaries |
| Checks | Start, each 0.25 time grid, before each thinning proposal, after each accepted jump; through `t0` | Same | Same |
| Retention / cutoff | First monitored tube exit rejects parent; otherwise retain to `t0` | Same | Same |
| Pulse and release | Frozen `k±(mc)` to `t0+ell`, then feedback | Fixed total `a(mc)` and drift `v` to `t0+ell`, then feedback | Frozen member rates at its secant minimizer, then member feedback |
| Readout / end | Record release field; read at `T10=t0+min(t0,10ell)` and `T100=t0+min(t0,100ell)`; stop at `T100` | Same | Same |

No parent monitoring occurs before `t0/2`. Tube exit between monitoring instants is not checked. Rejected parent records are retained; rejected parents have no branches. Readout success is `Phi>mc` for 1→2/A and `Phi<mc` for 2→1. Branch seeds are distinct within each cell. The exact seeds and every parent/branch record are stored in the two SQLite files.
"""
    (HERE / "PROTOCOL.md").write_text(text)


def make_grid():
    plan = json.loads((HERE / "plan.json").read_text())
    rows = []
    for row in plan["a_grid_convergence"]:
        rows.append(dict(source="A", t0=row["t0"], target=row["target"], model="matched-release",
                         endpoint="basin", step=row["step"], ell_c="", w_c=row["w_c"]))
    for row in plan["c_grid_convergence"]:
        rows.append(dict(source=row["figure"], t0=row["t0"], target="", model=row["model"],
                         endpoint=row["endpoint"], step=row["step"], ell_c=row["ell_c"], w_c=row["w_c"]))
    save_csv("C_grid.csv", rows)


def make_report():
    make_protocol()
    make_grid()
    plan = json.loads((HERE / "plan.json").read_text())
    supplement_path = HERE / "plan_v2_B.json"
    supplement = json.loads(supplement_path.read_text()) if supplement_path.exists() else None
    ay_source = supplement["ay_source"] if supplement else plan["ay_source"]
    ay_hash = supplement["ay_sha256"] if supplement else plan["ay_sha256"]
    a_stats = json.loads((HERE / "A_stats.json").read_text())
    b_stats = json.loads((HERE / "B_stats.json").read_text())
    c_rows = read_csv("C_thresholds.csv")
    a_fits = read_csv("A_fits.csv")
    a_logit = read_csv("A_release_logistic.csv")
    bins = read_csv("A_release_bins.csv")
    b_fits = read_csv("B_fits.csv")
    ccheck = json.loads((HERE / "C_s_neg_modes.json").read_text())

    lines = [
        "# BA 全量结果（pulse2）",
        "",
        f"时间均为 `date -u`。计划 {plan['start_utc']}–{plan['end_utc']}；A {a_stats['runs'][0]['start_utc']}–{a_stats['runs'][-1]['end_utc']}；B 运行和分析时间列于 `B_stats.json`。A+C 与 B 分别在启动词给定的 15、40 分钟墙钟上限内完成。",
        "",
        "结论状态：以下模拟比较、拟合和 Volterra 阈值均为**数值**，脚本和原始数据见本目录。脉冲时长是干预时长；结果不作为逃逸律检验。不画投稿图。",
        "",
        "## A · 匹配释放场",
        "",
        f"每年龄 180 次父路径尝试，保留 {a_stats['retention'][0]['hits']}/{a_stats['retention'][0]['denominator']}（t0=1e5）和 {a_stats['retention'][1]['hits']}/{a_stats['retention'][1]['denominator']}（t0=1e6）。父筛选与发布版逐条对照见 `PROTOCOL.md`；成功读出为 `Phi>mc`。每比例分母为合格父路径数；95%区间为 2,000 次父路径整群自助百分位区间（seed `1202629011`）。",
        "",
        "| 年龄 | wc；随机 w50 [95%区间]，n/长度；过渡混合长度数（mc；mid_share；high_share） |",
    ]
    for age in ("100000", "1000000"):
        data = [r for r in a_fits if r["t0"] == age and r["endpoint"] == "T10"]
        cells = [f"{r['target']}: {f(r['deterministic_w_c'],5)}; {f(r['w50'],5)} [{f(r['w50_lo95'],5)},{f(r['w50_hi95'],5)}], n={r['denominator_per_length']}, {r['mixed_lengths']}/13"
                 for r in data]
        lines.append(f"| {age} | " + "; ".join(cells) + " |")
    lines += [
        "",
        "每个目标的 13 个长度围绕确定性 wc±0.06 加密，并保留先导全低/全高对照。读出为 `T10=t0+min(t0,10ell)`、`T100=t0+min(t0,100ell)`；两者在此长度网格上相同。逐臂分子/分母和 Wilson-free parent-bootstrap 区间见 `A_curves.csv`。A 两年龄合格数为 172、180。",
        "实际释放场：所有 A 分支按该实测值排序成五个等数量箱，再按 w 将每箱平分。二项逻辑回归同时含实际释放场、w 两项预测变量，报告原始量纲斜率；按年龄整群重抽父路径 2,000 次并重拟合。完整目标分层系数、95%百分位区间和有效拟合数在 `A_release_logistic.csv`。",
        "",
        "| 联合全样本 | beta(Phi_release) [95%区间] | beta(w) [95%区间] | 有效/2000 |",
    ]
    phi = next(r for r in a_logit if r["target"] == "all" and r["endpoint"] == "T10" and r["predictor"] == "phi_release")
    wcoef = next(r for r in a_logit if r["target"] == "all" and r["endpoint"] == "T10" and r["predictor"] == "w")
    lines.append(f"| 全部 15,136 分支 | {f(phi['coefficient'],3)} [{f(phi['lo95'],3)},{f(phi['hi95'],3)}] | {f(wcoef['coefficient'],3)} [{f(wcoef['lo95'],3)},{f(wcoef['hi95'],3)}] | {phi['bootstrap_valid']} |")
    lines += ["",
              "分箱成功比例差及其父路径自助区间（同一重抽样本，分母是对应份额半箱中的分支数）见下表；箱内实际场仍有离散，边界、均值及两组各自分母见 `A_release_bins.csv`。",
              "",
              "| 实际释放场箱 | T10 低 w 成功 | T10 高 w 成功 | 高减低 [95%区间] |"]
    for row in bins:
        if row["endpoint"] == "T10":
            lines.append(f"| {row['bin']} | {row['low_hits']}/{row['low_denominator']}={f(row['low_proportion'],3)} | {row['high_hits']}/{row['high_denominator']}={f(row['high_proportion'],3)} | {f(row['difference'],3)} [{f(row['diff_lo95'],3)},{f(row['diff_hi95'],3)}] |")
    lines += [
        "",
        "## C · 标准脉冲确定性阈值",
        "",
        "图 2/3 标准脉冲用 `k±(mc)`。解 Volterra 方程并记录对应读出场首次上穿 mc 的 ell_c、w_c（确定性读出阈值，不等于随机半成功）。网格为 Δlog(1+s)=0.02、0.01、0.005；每个模型/年龄/读出在 `C_grid.csv` 中并列，最细网格与前一网格最大变化分别为 A：w 7.98e-5；C：w 1.30e-4、ell 110.35。",
        "图 2 七年龄的确定性阈值均低于存档实测 w50。s_neg 两个确定性读出阈值几乎重合；32 模 Radau 独立解以 rtol=1e-9 复核存档两个 ell50 处的场值（`C_s_neg_modes.json`），并确认两个读出对各自阈值的定位。数值结果不解释为逃逸。",
        "",
        "| 图/年龄/模型 | wc10；ellc10；存档 ell50 [95%区间]；存档 w50 [95%区间] |",
    ]
    grouped = {}
    for row in c_rows:
        grouped.setdefault((row["figure"], row["t0"], row["model"]), []).append(row)
    for (figure, age, model), group in grouped.items():
        one = next(r for r in group if r["endpoint"] == "T10")
        two = next(r for r in group if r["endpoint"] == "T100")
        note = (f"wc10={f(one['w_c'],6)}, ellc10={f(one['ell_c'],2)}; "
                f"ell50={f(one['ell50'],2)} [{f(one['ell50_lo'],2)},{f(one['ell50_hi'],2)}], "
                f"w50={f(one['w50'],6)} [{f(one['w50_lo'],6)},{f(one['w50_hi'],6)}]")
        if abs(float(one["w_c"])-float(two["w_c"])) > 1e-8:
            note += f"; wc100={f(two['w_c'],6)}, measured w50,100={f(two['w50'],6)} [{f(two['w50_lo'],6)},{f(two['w50_hi'],6)}]"
        lines.append(f"| {figure}/{age}/{model} | {note} |")
    lines += [
        "",
        "## B · 两个方向",
        "",
        f"设计来源 `{ay_source}`，SHA-256 `{ay_hash}`；缺陷旧文件被 v2 替代。按 mc 落入 (ju,j2) 判 1→2，落入 (j1,ju) 判 2→1，不依据键名。含基准、right_1–4、left_1–2；每方向 192 次父路径尝试，筛选半径 1，规则逐条见 `PROTOCOL.md`。每长度比例分母为该方向合格父路径数；95% 区间以 2,000 次父路径整群重抽、重新拟合 logistic(log ell) 的有效拟合 2.5/97.5 百分位，seed `1202629012`。",
        "| 成员 | y1→2 / y2→1 | 实测 w50 1→2 [95%区间]；2→1 [95%区间] | 混合长度数 |",
    ]
    for member in sorted({r["member"] for r in b_fits}):
        one = next(r for r in b_fits if r["member"] == member and r["direction"] == "1_to_2" and r["endpoint"] == "T10")
        two = next(r for r in b_fits if r["member"] == member and r["direction"] == "2_to_1" and r["endpoint"] == "T10")
        lines.append(f"| {member} | {f(one['y'],5)} / {f(two['y'],5)} | {f(one['w50'],5)} [{f(one['w50_lo95'],5)},{f(one['w50_hi95'],5)}]; {f(two['w50'],5)} [{f(two['w50_lo95'],5)},{f(two['w50_hi95'],5)}] | {one['mixed_lengths']}/{two['mixed_lengths']} |")
    lines += [
        "",
        "## 复现与文件完整性",
        "",
        "`A_raw.sqlite`、`B_raw.sqlite` 为逐父/逐分支原始结果，保留释放场、筛选、seed、读出与批次时间。全部比例分母、逐长度曲线、拟合区间和种子见 `A_curves.csv`、`A_fits.csv`、`B_curves.csv`、`B_fits.csv`、`A_stats.json`、`B_stats.json`；代码、完整网格收敛和 AY 输入哈希见本目录。归档 SHA256SUMS 276 项复核全通过。本目录字节数与 SHA-256 见 `FILE_MANIFEST.tsv`。任务完成后停止。",
    ]
    if len(lines) > 80:
        raise ValueError(f"REPORT_BA.md exceeds 80 lines: {len(lines)}")
    (HERE / "REPORT_BA.md").write_text("\n".join(lines) + "\n")
    return len(lines)


def make_manifest():
    manifest = HERE / "FILE_MANIFEST.tsv"
    records = []
    for path in sorted(p for p in HERE.rglob("*") if p.is_file() and p != manifest):
        data = path.read_bytes()
        records.append((path.relative_to(HERE).as_posix(), len(data), hashlib.sha256(data).hexdigest()))
    with manifest.open("w") as handle:
        handle.write("file\tbytes\tsha256\n")
        for row in records:
            handle.write("{}\t{}\t{}\n".format(*row))
    for name, size, digest in records:
        data = (HERE / name).read_bytes()
        assert len(data) == size and hashlib.sha256(data).hexdigest() == digest
    print(f"REPORT_BA.md: {make_report()} lines")
    print(f"FILE_MANIFEST.tsv: {len(records)} files")
    print(manifest.read_text(), end="")
    data = manifest.read_bytes()
    print(f"FILE_MANIFEST.tsv\t{len(data)}\t{hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    make_report()
    make_manifest()
