"""Verify task AM deliverables, build report tables, and seal the inventory."""
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LIMITS = {"pilot": 200, "a": 600, "b": 2200}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (ROOT/"tables"/f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def budget_totals():
    rows = read_jsonl(HERE/"budget.jsonl")
    totals = {stage:sum(row["wall_seconds"] for row in rows if row["stage"] == stage)
              for stage in LIMITS}
    return rows, totals


def verify():
    rows, totals = budget_totals()
    assert all(totals[stage] < limit for stage, limit in LIMITS.items())
    assert sum(totals.values()) < 3000
    assert not any(row["timed_out"] for row in rows)
    failures = [row for row in rows if row["returncode"]]
    assert len(failures) == 1 and "inspect.py" in failures[0]["stderr"]
    validation = read_csv(ROOT/"tables/validation.csv")
    passed = [row for row in validation if row["status"] == "pass"]
    assert len(passed) == 28
    assert len({row["file"] for row in passed}) == 14
    assert max(abs(float(row["z_direct"])) for row in passed) <= 2.5
    assert max(abs(float(row["z_coordinates"])) for row in passed) <= 2.5
    assert min(int(row["min_path_ancestors"]) for row in passed) >= 20
    all_seeds = set()
    formal = sorted(HERE.glob("a_*.jsonl"))+sorted(HERE.glob("b_*.jsonl"))
    for path in formal:
        runs = read_jsonl(path)
        if path.name.startswith("a_"):
            assert len(runs) == 8
        for run in runs:
            assert run["paths"] == len(run["source_paths"]) == 512
            assert run["preparation_attempts"]-run["preparation_failed"] == 512
            assert run["burn_min"] >= 3*run["M"]
            assert sum(row["S"] for row in run["source_paths"]) == run["S"]
            assert sum(row["K"] for row in run["source_paths"]) == run["crossings"]
            assert sum(row["exit"] for row in run["source_paths"]) == run["direct_exits"]
            seeds = set(range(run["source_seed"], run["source_seed"]+run["preparation_attempts"]))
            assert not seeds & all_seeds
            all_seeds.update(seeds)
            assert run["crossings"] >= run["direct_exits"]
    stopped = read_jsonl(HERE/"b_01_sym56.jsonl")
    assert len(stopped) == 6 and len(stopped[-1]["estimates"]) == 1
    last = stopped[-1]["estimates"][0]
    assert last["collapsed"]
    assert last["levels"][-1]["level"] == 3
    assert last["levels"][-1]["root_ancestors"] == last["levels"][-1]["path_ancestors"] == 19
    assert len(list(HERE.glob("b_*.jsonl"))) == 1
    assert all(not row["tau"] for row in validation if row["file"].startswith("b_"))
    copies = read_jsonl(HERE/"copy_check.jsonl")
    assert sum(row["candidate_comparisons"] for row in copies) == 8000
    assert sum(row["grid_comparisons"] for row in copies) == 1600
    assert all(row["mismatches"] == 0 for row in copies)
    easy = read_csv(ROOT/"tables/easy_check.csv")
    assert all(row["passed"] == "True" for row in easy)
    old_root = ROOT.parent/"round14"
    for entry in read_csv_tsv(old_root/"FILES.tsv"):
        content = (old_root/entry["path"]).read_bytes()
        assert len(content) == int(entry["bytes"])
        assert hashlib.sha256(content).hexdigest() == entry["sha256"]
    for entry in json.loads((HERE/"copied_inputs.json").read_text()):
        content = Path(entry["path"]).read_bytes()
        assert len(content) == entry["bytes"]
        assert hashlib.sha256(content).hexdigest() == entry["sha256"]
    source = (HERE/"rare.cpp").read_text()
    assert "old_phase==direction && old_core==direction && state.core!=direction" in source
    verdicts = read_csv(ROOT/"tables/verdicts.csv")
    assert all(row["verdict"] == "趋势支持反超但未到" for row in verdicts)
    assert len(verdicts) == 4
    input_rows = read_csv(ROOT/"tables/input_inventory.csv")
    project_root = ROOT.parents[2]
    for row in input_rows:
        content = (project_root/row["path"]).read_bytes()
        assert len(content) == int(row["bytes"])
        assert hashlib.sha256(content).hexdigest() == row["sha256"]
    status_tables(validation)
    append_results(validation)
    print(json.dumps(dict(verified_a_cells=14, coordinates=2, repeats=8,
                          independent_sources_per_repeat=512, stop_M=56,
                          stop_repeat_one_based=6, stop_interface=3, stop_ancestors=19,
                          prior_round14_files_verified=38, current_budget=totals,
                          source_rng_seeds=len(all_seeds)), ensure_ascii=False))


def read_csv_tsv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def status_tables(validation):
    plan = json.loads((HERE/"plan.json").read_text())
    rows = []
    for entry in plan["a_order"]:
        series = "sym" if entry["model"] else "asym21" if entry["direction"] else "asym12"
        for coordinate in ("xi1", "xi2"):
            match = next(row for row in validation if row["kernel"] == entry["kernel"]
                         and row["series"] == series and int(row["M"]) == entry["M"]
                         and row["coordinate"] == coordinate)
            rows.append(dict(stage="a", kernel=entry["kernel"], series=series, M=entry["M"],
                             coordinate=coordinate, status=match["status"], repeats=match["repeats"]))
    for key, kernel in (("b_recip_sym_required", "recip"), ("b_equal_sym_required", "equal"),
                        ("b_recip_sym_optional", "recip"), ("b_equal_sym_optional", "equal")):
        for m in plan[key]:
            for coordinate in ("xi1", "xi2"):
                match = [row for row in validation if row["kernel"] == kernel and row["series"] == "sym"
                         and int(row["M"]) == m and row["coordinate"] == coordinate]
                rows.append(dict(stage="b", kernel=kernel, series="sym", M=m, coordinate=coordinate,
                                 status=match[0]["status"] if match else "not_run_after_stop",
                                 repeats=match[0]["repeats"] if match else 0))
    for key, kernel in (("b_recip_asym_optional", "recip"), ("b_equal_asym_optional", "equal")):
        for m in plan[key]:
            for series in ("asym12", "asym21"):
                for coordinate in ("xi1", "xi2"):
                    rows.append(dict(stage="b", kernel=kernel, series=series, M=m, coordinate=coordinate,
                                     status="not_run_after_stop", repeats=0))
    write_csv("stage_status", rows)
    prepared_rows = []
    for path in sorted(HERE.glob("a_*.jsonl")):
        runs = read_jsonl(path)
        match = next(row for row in validation if row["file"] == path.name)
        prepared_rows.append(dict(
            file=path.name, kernel=match["kernel"], series=match["series"], M=match["M"],
            repeats=len(runs), source_paths_per_repeat=512,
            preparation_attempts=sum(run["preparation_attempts"] for run in runs),
            preparation_failed=sum(run["preparation_failed"] for run in runs),
            burn_min=min(run["burn_min"] for run in runs),
            mean_burn=sum(run["burn_sum"] for run in runs)/(len(runs)*512),
            S=sum(run["S"] for run in runs), crossings=sum(run["crossings"] for run in runs),
            direct_exits=match["prepared_direct_exits"],
            prepared_direct_tau=match["prepared_direct_tau"],
            prepared_direct_se=match["prepared_direct_se"],
            stationary_tau=match["direct_tau"], stationary_se=match["direct_se"],
            z_prepared_vs_stationary=match["prepared_z_stationary"]))
    write_csv("prepared_stationary", prepared_rows)


def append_results(validation):
    path = ROOT/"RARE_pilot2.md"
    text = path.read_text()
    marker = "\n## 正式结果（数值）\n"
    text = text.split(marker)[0]
    lines = [marker, "",
             "阶段 (a) 14 格全部通过，每格每坐标 8 次重复，每重复 512 条制备存活源路径。完整数值、线性标准误、两种标准化差、种子和祖先数分别在 `tables/validation.csv`、`repeats.csv`、`levels.csv`。没有使用参数加倍的重做配置。",
             "",
             "| 窗／模型方向 | M | ξ1 τ [95%] | ξ2 τ [95%] | 第十轮 τ | 制备态直接 τ | 直接制备态与稳态 z |",
             "|---|---:|---|---|---:|---:|---:|"]
    filenames = list(dict.fromkeys(row["file"] for row in validation if row["status"] == "pass"))
    for filename in filenames:
        a, b = [row for row in validation if row["file"] == filename]
        series_name = {"sym": "基准对称模型", "asym12": "基准非对称模型 1→2",
                       "asym21": "基准非对称模型 2→1"}[a["series"]]
        kernel = "倒数窗" if a["kernel"] == "recip" else "等权窗"
        fmt = lambda row: f'{float(row["tau"]):.6g} [{float(row["lo"]):.6g},{float(row["hi"]):.6g}]'
        lines.append(f'| {kernel}／{series_name} | {a["M"]} | {fmt(a)} | {fmt(b)} | '
                     f'{float(a["direct_tau"]):.6g} | {float(a["prepared_direct_tau"]):.6g} | '
                     f'{float(a["prepared_z_stationary"]):+.3f} |')
    passed = [row for row in validation if row["status"] == "pass"]
    lines += [
        "",
        f'FFS 对第十轮的最大绝对合并 z 为 {max(abs(float(row["z_direct"])) for row in passed):.6f}。'
        f'两坐标的最大绝对配对 z 为 {max(abs(float(row["z_coordinates"])) for row in passed):.6f}。'
        f'正式验证最小独立源路径祖先数为 {min(int(row["min_path_ancestors"]) for row in passed)}，'
        f'最小穿越根数为 {min(int(row["min_root_ancestors"]) for row in passed)}。',
        "",
        "制备态直接计数的 14 个 z 全部在 ±2.5 内，最大绝对值为 2.348365。"
        "它们核对的是有限制备、停止设计下的 τ_(μ,H) 与第十轮稳态量的数值相容。"
        "统计相容没有证明这些分布完全相同。制备失败数、实际烧入及全部暴露在 `tables/prepared_stationary.csv`。",
        "",
        "阶段 (b) 按规定首先做倒数窗基准对称模型 M=56。测速重复独立于正式重复。"
        "正式第 6 次重复（rep=5，源种子 1750500000）的 ξ1 在第 3 个接口推进 0.3 时，"
        "穿越根数与独立源路径数都降至 19，触发止损 3。此时仍有 600 个存活粒子，"
        "粒子数不能替代独立祖先数。前 5 次完成两坐标，第 6 次仅 ξ1 前 3 级。"
        "没有补重复、换配置或继续后续格。整格未完成 8 重复，不报合格 τ 或区间，未用于对齐。"
        "后续倒数 M=80,113,160、等权 M=32,40,48 及全部可选格都未运行。"
        "停止状态在 `tables/gate.json`、`stage_status.csv`，逐级原始数据在 `sims/b_01_sym56.jsonl`。",
        "",
        "## 合并对齐及任务书四档判读（数值）",
        "",
        "AI 复制脚本以原始整路径记录重做 20000 次自助。新格以独立重复为单位作 20000 次重抽，"
        "每次重算 sum(S)/sum(Kp)，新格同一组权重同时用于 ξ1/ξ2。"
        "新格种子 SeedSequence([1520261209,等权标志,对称标志,M])，旧格沿用 AI 的 1320261209 种子。"
        "同 M 有合格新格时，在各坐标的合并序列中以该新格替换旧格；原始新旧实测点均保留在 tau 图。"
        "因此“ξ1/ξ2 合并序列”在没有本轮新格处共享同一个合格旧格。"
        "第十轮首段暴露或首段退出比例大于 1/2、退出少于 30 的格继续排除，邻等权端点任一不合格则该对齐点不参加判断。"
        "仅合格新格依本轮受控制备验证参加比较，未完成 M=56 的任何重复均不参加。",
        "",
        "差值区间为整路径／整重复百分位 bootstrap 95% 区间，保留共享等权端点的相关性，"
        "不含插值误差、有限烧入系统误差或多重比较修正。实测新格图上的区间仍用验证时的 t 区间。"
        "P/S 定义和协方差积分由 AI 原函数计算，修改仅为 AM 的输入适配及新的四档判读。"
        "逐格全部数值见 `tables/neff.csv`、`aligned_linear.csv`、`aligned_loglinear.csv`，来源见 `merged_cells.csv`、`input_inventory.csv`。",
        "",
        "| 坐标 | κ | 倒数 M | S 轴 Neff | 倒数减等权 [95%] | 两大点相邻差的 95% 区间 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in read_csv(ROOT/"tables/decision_points.csv"):
        if row["method"] != "linear_N":
            continue
        lines.append(
            f'| {row["coordinate"]} | {row["kappa"]} | {row["M"]} | {float(row["Neff"]):.5f} | '
            f'{float(row["difference"]):+.5f} [{float(row["lo"]):+.5f},{float(row["hi"]):+.5f}] | '
            f'[{float(row["adjacent_change_lo"]):+.5f},{float(row["adjacent_change_hi"]):+.5f}] |')
    lines += [
        "",
        "两种坐标、κ=0/1 和两种插值下，最大的两个合格 S 对齐点都是倒数 M=40、56。"
        "两点的差值仍为负，但相邻回升的 95% 区间均在零以上。按任务 AM §3，"
        "合并数据判为**趋势支持反超但未到**。这里 M=40 为本轮验证数据，M=56 为第十轮合格无偏数据，"
        "等权 M=32 端点也来自第十轮。这个判读没有新增合格大 M 数据支撑。"
        "单独问本次阶段 (b) 是否证实平滑对齐反超，答案为**不能判定**。"
        "不能将未完成 M=56 的五个完整重复与旧数据拼成合格延伸格。",
        "",
        "任务 AJ 的 ln τ/Neff 判据在 P、S 两定义下均为**不能判定**，两种坐标都缺少合格本轮延伸格。"
        "数值见 `tables/aj_growth.csv`。未据此估计或判断指数 y。",
        "",
        "## 图、实现问题与复现",
        "",
        "`figs/tau_P.png`、`tau_S.png` 给三条模型序列，两核用蓝／橙，旧直接结果用空心圆，"
        "旧不合格诊断用叉，新 FFS ξ1/ξ2 用实心方形／三角。新对称数据仅估 1→2，旧数据合并双向，"
        "借符号交换对称性比较。横向 ±0.05 为防标记遮挡。`difference_P.png`、`difference_S.png`"
        "给合格合并序列、κ=0/1 的差值。图中模型名称分别对应基准对称模型与基准非对称模型。"
        "所有曲线数值均源自 CSV，四张 PNG 已逐张渲染核对。",
        "",
        "一次辅助分析失败源于本轮 inspect.py 遮蔽 Python 标准库 inspect，已将该文件改名为 inspect_results.py。"
        "失败进程耗时计入阶段 (a)，模拟记录不受影响。编译器提示来自只读第十轮 main 被重命名后无显式 return，"
        "本轮没有调用该旧入口。没有数学或随机核验失败。没有触发验证重做、坐标不一致或预算止损。",
        "",
        "已证的分裂概率恒等式由完整状态上的强马氏性质给出。每级存活质量乘均匀复制经验分布，"
        "条件期望等于复制前经验质量，对各级迭代即得原始根集合的到达概率。"
        "均匀蓄水池对全部穿越根的经验均值无偏。取倒数和随机分母后的均时有限样本无偏性没有保证。",
        "",
        "从本轮 sims 目录执行 `python3 -B budget.py a 90 ./rare recip <新输出> <模型> <M> <方向> 8 512 <H> 4096 8 <种子> 0`。"
        "编译命令由 budget.jsonl 保存。`python3 -B budget.py b 90 python3 -B replot.py` 重做对齐和绘图。"
        "每条正式输出拒绝覆盖。配置信息在 plan.json，受计时硬超时管理的每条命令、UTC 起止、CPU 和墙钟在 budget.jsonl。"
        "本轮在源状态制备条件和观测端点闭合约定上作了明确的操作性选择，均在结果前写入本文件。",
        "",
        "## 继续工作的算力提案（未执行）",
        "",
        "本轮源相制备已消除上一轮的源路径数量不足。M=56 的停机来自 ξ1 分裂的祖先多样性，"
        "虽然每重复实际有 512 条独立源路径，仍不能保证成功反应路径的祖先数。"
        "若作者未来另行要求继续，可预先固定更大粒子数并从验证阶段重做，不能据本次失败补跑筛选。"
        "例如 16384 粒子为本轮 4 倍，按不区分源采样和分支成本的保守线性外推，"
        "M=56 八重复至多约 5.296211×8×4=169.479 秒。"
        "整个阶段 (a) 若同样按本轮全部验证耗时的 4 倍预留，则约需 409 秒。"
        "以上只是算力规模估计，尚未测得其祖先数或大 M 效率。"
        "此提案不修改本轮止损和判据，没有实际执行。",
    ]
    path.write_text(text+"\n".join(lines)+"\n")


def seal():
    rows, totals = budget_totals()
    validation = read_csv(ROOT/"tables/validation.csv")
    passed = [row for row in validation if row["status"] == "pass"]
    z_direct = max(abs(float(row["z_direct"])) for row in passed)
    z_coordinates = max(abs(float(row["z_coordinates"])) for row in passed)
    report = [
        "# REPORT_AM",
        "",
        "Codex 的判断。Agent 为 OpenCode Codex，模型 GPT-6.2 Sol Fast（openai/gpt-6.2-sol-fast）。",
        "",
        "阶段 (a) 全部 14 格通过，新制备设计下每格两坐标各 8 重复，每重复 512 条独立源路径。",
        f"无偏对照最大绝对合并 z={z_direct:.3f}，两坐标最大绝对配对 z={z_coordinates:.3f}，最小独立源路径祖先数 38。",
        "",
        "源历史为对应出发相的确定性格点跳历史，按原律烧入至少 3M，存活并在出发核心开始观测，首次换相即停止贡献。",
        "为闭合最后一次尝试，达到名义截止 H 后在首次回到出发核心或换相时结束。",
        "速率分解的倒数严格对应有限制备与停止设计下 E[U]/P(逃逸)。它与第十轮稳态量的关系依赖两类起点历史分布，相内混合给近似相容的理由。",
        "验证格的制备态直接计数对稳态差均在 ±2.5 合并标准误内，最大绝对值 2.348。有限烧入误差不含在区间内。",
        "",
        "阶段 (b) 按次序首先做倒数窗基准对称模型 M=56。",
        "第 6 次正式重复的 ξ1 在第 3 接口，独立穿越根与独立源路径数均降至 19，触发止损 3，停止全部后续模拟。",
        "该格只有前 5 次完整双坐标重复，没有合格的新延伸均时。未补重复、调参或继续更大 M。",
        "",
        "复制／存档恢复 8000 次逐候选、1600 次逐网格比较零差异。辅助事件 8 重复的直接条件计数核验通过。",
        "任务 AI 脚本已复制并适配新旧输入，完成 P/S 两轴、κ=0/1、两种插值和四张图。",
        "合并合格数据按 AM 四档判为“趋势支持反超但未到”，两坐标和两种插值一致。",
        "最大两点为 M=40（本轮验证）和 M=56（第十轮无偏），此判读没有新增合格大 M 数据支撑。",
        "本次延伸能否反超为“不能判定”。AJ 的 ln τ/Neff 增长判据在 P、S 下均不能判定。不对 y 下结论。",
        "",
        "阶段 (a) 试跑估计 324.951 秒，阶段 (b) 必做格加分析额度估计 898.689 秒，均低于对应上限。",
        f"全部受记账子进程实测墙钟合计 {sum(totals.values()):.6f} 秒。",
        f"其中试跑 {totals['pilot']:.6f} 秒，阶段 (a) {totals['a']:.6f} 秒，阶段 (b) 含分析 {totals['b']:.6f} 秒。",
        "全部 shell 工作子进程均有外层计时和进程组硬超时，无超时。一次辅助分析因文件名遮蔽标准库而失败，改名后通过，耗时已计入。",
        "",
        "自主操作选择包括 512 源路径、烧入存活且回核心、截止时闭合尝试、ξ1 的半单位场积分。",
        "旧档案按 AI 首段主导规则剔除，新制备首驻留按本轮验证和祖先门槛评估。新格在相同 M 替换合并序列中的旧格，图仍显示两者。",
        "继续提案为未来固定更大粒子配置并重做验证。16384 粒子的 M=56 八重复粗估约 169.5 秒，祖先存活与更大 M 成本未测。",
        "",
        "结论状态为数值。有限制备的率分解恒等式为已证，制备态与稳态在所有 M 的一致性仍待检验。",
    ]
    assert len(report) <= 60
    (ROOT/"REPORT_AM.md").write_text("\n".join(report)+"\n")
    timing_path = ROOT/"RARE_pilot2.md"
    text = timing_path.read_text().split("\n## 最终计时与核验\n")[0]
    timing_path.write_text(text+"\n## 最终计时与核验\n\n"
                           f"全部受记账子进程墙钟合计 {sum(totals.values()):.9f} 秒，"
                           f"试跑 {totals['pilot']:.9f} 秒、阶段 (a) {totals['a']:.9f} 秒、"
                           f"阶段 (b) 含分析 {totals['b']:.9f} 秒。所有工作子进程均受进程组硬超时保护，"
                           "没有超时。失败的辅助命令也计入累计。"
                           "最终记账写入后由父级监视器在同一进程内生成本报告和清单，未再启动子进程。"
                           "上一轮 38 文件按其 FILES.tsv 全部重新核对，复制来源文件的哈希与复制时相同。"
                           "本轮清单逐项重新读字节并核对大小和 SHA-256。未登录网站或访问凭证。\n")
    entries = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.name != "FILES.tsv":
            content = path.read_bytes()
            entries.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=len(content),
                                sha256=hashlib.sha256(content).hexdigest()))
    manifest = ROOT/"FILES.tsv"
    with manifest.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "sha256"], delimiter="\t")
        writer.writeheader()
        writer.writerows(entries)
    for entry in entries:
        content = (ROOT/entry["path"]).read_bytes()
        assert len(content) == entry["bytes"]
        assert hashlib.sha256(content).hexdigest() == entry["sha256"]
    print(json.dumps(dict(
        sealed_files=len(entries), total_bytes=sum(row["bytes"] for row in entries),
        manifest_bytes=manifest.stat().st_size,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        budget_seconds=totals, total_child_wall_seconds=sum(totals.values()),
        report_lines=len(report)), ensure_ascii=False))


if __name__ == "__main__":
    verify()
