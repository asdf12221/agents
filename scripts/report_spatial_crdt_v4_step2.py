#!/usr/bin/env python3
"""Render the frozen comparisons as a report and standalone plots."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "spatial-crdt-v4-step2"
import matplotlib.pyplot as plt


CASES = ("vsi40", "rendered40", "mario200")
NAMES = ("VSI-Bench", "Rendered-GT", "MaRiO")
PREFIX = "discrete_bearing/"
FULL = PREFIX + "none/default/spatial_crdt_full"
AUDIT = PREFIX + "none/default/crdt_audit_only"
RAW = PREFIX + "none/default/crdt_raw"
SINGLE = PREFIX + "none/default/single_view"
CENTRAL = PREFIX + "none/default/centralized_concat"
OFF = PREFIX + "none/no_queries/spatial_crdt_full"
GT = PREFIX + "gt_oracle/default/spatial_crdt_full"


def table(header, rows):
    fmt = lambda xs: "| " + " | ".join(map(str, xs)) + " |"
    return "\n".join(map(fmt, [header, ["---"] * len(header), *rows]))


def short(x):
    return f"{x['correct']}/{x['n']} ({100*x['correct']/x['n']:.1f}%)"


def transition(x):
    return f"+{x['wrong_to_correct']}/−{x['correct_to_wrong']}（{x['n']} 题）"


def budget(group):
    return sum(group["mean_tokens"].values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    root = p.parse_args().run
    results = [json.loads((root / f"{key}-summary.json").read_text()) for key in CASES]
    assert all(not r["partial"] for r in results)
    groups = [r["groups"] for r in results]
    baselines = [r["historical_step1"][FULL] for r in results]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True, layout="constrained")
    for ax, name, versions, previous in zip(axes, NAMES, groups, baselines):
        oldc = previous["step1_counts"]
        accuracy = lambda c: 100 * c["correct"] / c["n"]
        keys = (AUDIT, OFF, FULL)
        items = [(budget(versions[k]), accuracy(versions[k]["counts"])) for k in keys]
        prev = (sum(previous["step1_mean_tokens"].values()), accuracy(oldc))
        for (x, y), lbl, style, col, offset in zip(
            items + [prev], ("Step 2 audit", "Step 2 no independent trigger", "Step 2 full", "Step 1 full"),
            ("s", "^", "o", "X"), ("#6150a3", "#435a60", "#00806e", "#9b501f"),
            ((2, 11), (3, -14), (5, 11), (3, 10)),
        ):
            ax.scatter(x, y, s=75, marker=style, color=col, label=lbl)
            ax.annotate(f"{x:.0f}", (x, y), xytext=offset, textcoords="offset points", fontsize=8)
        ax.annotate("", xy=items[-1], xytext=prev, arrowprops=dict(arrowstyle="->", alpha=.35))
        ax.set_title(name)
        ax.axvline(200, linestyle="--", color="#aaaaaa", linewidth=1)
        ax.set_xlim(150, 925)
        ax.set_ylim(22, 72)
        ax.set_xlabel("Mean text tokens / question")
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Accuracy (%)")
    axes[-1].legend(loc="upper right", fontsize=8)
    for suffix in ("png", "svg"):
        path = root / f"accuracy-communication.{suffix}"
        fig.savefig(path, dpi=180, metadata={"Date": None} if suffix == "svg" else None)
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)

    fulls = [g[FULL] for g in groups]
    main_group, baseline, last = fulls[-1], baselines[-1], results[-1]
    old_tok = sum(baseline["step1_mean_tokens"].values())
    new_tok = budget(main_group)
    subset = last["paired"][AUDIT + " -> " + FULL + " [repair sent]"]
    counts = main_group["counts"]
    old_counts = baseline["step1_counts"]
    m1, m2 = baseline["step1_mean_tokens"], main_group["mean_tokens"]
    down_per_call = lambda m, c: m["repair_requests"] * c["n"] / max(1, c["repair_call_count"])
    mc = last["paired"][AUDIT + " -> " + FULL]
    headline = (
        f"MaRiO 完整组 {short(main_group['counts'])}，只审计组 {short(groups[-1][AUDIT]['counts'])}。"
        f"实际发出复核的 {subset['n']} 题里，复核改对 {subset['wrong_to_correct']} 题、改错 {subset['correct_to_wrong']} 题。"
        f"完整组文本通信从 Step 1 的 {old_tok:.1f} 降到 {new_tok:.1f} token/题（降幅 {100*(1-new_tok/old_tok):.1f}%），"
        f"低于 200 token 的有 {main_group['counts']['questions_under_200_total_text_tokens']}/200 题。"
    )
    accuracy_rows = [(title, *[short(g[k]["counts"]) if k in g else "—" for g in groups])
                     for title, k in (("单视角", SINGLE), ("集中全图", CENTRAL), ("CRDT 原始", RAW),
                                      ("CRDT 只审计", AUDIT), ("Step 2 完整", FULL),
                                      ("关独立遮挡触发", OFF), ("真值位姿 + Step 2 完整", GT))]
    accuracy_rows += [("Step 1 完整（历史对照）", *[short(b["step1_counts"]) for b in baselines])]
    pairs = []
    for label, key in (("单视角 → Step 2 完整", SINGLE), ("集中全图 → Step 2 完整", CENTRAL),
                       ("只审计 → Step 2 完整", AUDIT), ("关独立遮挡触发 → Step 2 完整", OFF)):
        vals = []
        for r in results:
            v = r["paired"].get(key + " -> " + FULL)
            if key == OFF:
                off = r["paired"][FULL + " -> " + OFF + " [dispatch differs]"]
                v = dict(n=off["n"], wrong_to_correct=off["correct_to_wrong"], correct_to_wrong=off["wrong_to_correct"])
            vals.append(transition(v) if v else "—")
        pairs.append((label + ("（仅派发变化题）" if key == OFF else ""), *vals))
    pairs.extend([
        ("只审计 → Step 2 完整（仅实际复核题）", *[transition(r["paired"][AUDIT+" -> "+FULL+" [repair sent]"]) for r in results]),
        ("Step 1 完整 → Step 2 完整", *[transition(b["paired"]["all"]) for b in baselines]),
        ("Step 1 完整 → Step 2 完整（仅两版均复核）", *[transition(b["paired"]["repaired_in_both"]) for b in baselines]),
    ])
    protocol_rows, tokens = [], []
    for name, result in zip(NAMES, results):
        for label, key in (("完整", FULL), ("关独立触发", OFF), ("真值位姿", GT), ("只审计", AUDIT)):
            g = result["groups"].get(key)
            if not g:
                continue
            c = g["counts"]
            s = g["stages"].get("patch_round0", {})
            a = g["stages"].get("patch_repair", {})
            m = g["mean_tokens"]
            f = lambda *keys: " / ".join(str(c.get(k, 0)) for k in keys)
            if key != AUDIT:
                protocol_rows.append((name, label, f"{s.get('first_schema_ok',0)}/{s.get('first',0)}",
                                      f"{a.get('first_schema_ok',0)}/{a.get('first',0)}",
                                      f("repair_questions", "repair_call_count"),
                                      f("reported_occlusion_tasks", "dispatched_occlusion_tasks", "marked_resolved_occlusion_tasks"),
                                      f("occlusion_recipient_deliveries", "deliveries_without_response"),
                                      f("response_seen", "response_not_seen", "response_uncertain", "response_missing"),
                                      f("blocked_cross_agent_retractions", "blocked_inactive_retractions", "blocked_unassigned_task_closures"),
                                      f("gated_out_guess_ops"), a.get("removed_live_dot", 0),
                                      f("violations_decreased", "violations_increased")))
            tokens.append((name, label, f"{m['accepted_patch']:.1f}", f"{m['repair_requests']:.1f}",
                           f"{budget(g):.1f}", f"{c['questions_under_200_total_text_tokens']}/{c['n']}"))
        prev = result["historical_step1"][FULL]
        m, c = prev["step1_mean_tokens"], prev["step1_counts"]
        tokens.append((name, "Step 1 完整", f"{m['accepted_patch']:.1f}", f"{m['repair_requests']:.1f}",
                       f"{sum(m.values()):.1f}", f"{c['questions_under_200_total_text_tokens']}/{c['n']}"))

    report = [
        "# SpatialCRDT v4 Step 2：复核协议与通信实验",
        "",
        f"2026 年 12 月 1 日 · 4 张 RTX 4090 · 280 道冻结题 · "
        f"{sum(g['counts']['n'] for rs in groups for g in rs.values()):,} 条真实 VLM 对照记录。",
        "",
        headline,
        "",
        "## 实验设置",
        "",
        "按 [Step 1 的协议](../spatial-crdt-v4-step1-20261201/report.md)复跑同一批数据：VSI-Bench 40（Qwen3-VL-4B，6 帧按时间分给两个 Agent），"
        "Rendered-GT 40（Qwen3-VL-8B，2–3 视角，另加真值位姿），MaRiO 200（Qwen3-VL-8B，2–3 视角，不给相机外参）。"
        "三套有序输入哈希均与 Step 1 完全一致。HF + xgrammar、离散方位和深度序、每个 Patch 最多 512 个生成 token、最多一轮复核。"
        "关独立触发只禁止遮挡请求自己启动复核；几何审计启动时仍能一起派发。历史自然语言讨论只作 Step 1 参考，本轮没有重跑。"
        "Agent 各看自己的视图；主 Agent 最终读自己的 RGB 和聚合场景。全部调用在本地协调器中模拟，未测试跨主机链路。"
        "VSI 是同一视频的时序切分，Rendered-GT 用于可控回归，MaRiO 是固定诊断子集，不能代替全量主基准。",
        "",
        "## 准确率与逐题变化",
        "",
        table(("条件", *NAMES), accuracy_rows), "",
        table(("配对方向（+ 改对，− 改错）", *NAMES), pairs), "",
        "配对逐题核对题 ID 和标签；探索性的精确 McNemar p 值见汇总。Step 2 连首轮的系统提示和 schema 也改了，"
        "因此跨版本准确率变化不能单独归因于复核提示缩短或权限校验；同版本只审计对完整的比较更直接。",
        "",
        "## 复核过程与通信",
        "",
        table(("数据", "条件", "首轮首试合规", "复核首试合规", "复核题 / 调用", "遮挡任务生成 / 派发 / 关闭",
               "投递 / 未回填", "看到 / 未看到 / 不确定 / 缺状态", "拦截他人 / 非活动 / 未指派",
               "拦截猜测操作", "有效撤回引用", "冲突减少 / 增加题"), protocol_rows), "",
        "独立 Draft 7 验证用于统计格式。派发和关闭按题内唯一任务算，投递和未回填按任务–接收者算，四种状态按生效的回填操作算。"
        "“未回填”指接收者没有产生对应的生效回填，“缺状态”指有回填但省略了状态。“看到”只表示模型自报，"
        "“关闭”表示任务进入布尔结束状态。拦截和有效撤回由协议实际入状态的操作核验；同一引用重复被写时不重复计为有效撤回。"
        "首轮几何触发见逐题 summary 中的 `round0_audit_trigger_questions`；`DISCONNECTED_ABSTAIN` 表示坐标系未连通，最终模型仍可作答。",
        "",
        f"MaRiO 下发从 {old_counts['repair_call_count']} 次降到 {counts['repair_call_count']} 次；"
        f"每次复核的下行提示均值也从 {down_per_call(m1, old_counts):.1f} 缩到 {down_per_call(m2, counts):.1f} token。"
        f"两者共同降低每题开销。完整组对只审计组的全量配对为 {transition(mc)}，未形成可靠的复核收益；"
        "不能从请求变短或关闭数变多推断视觉证据更可靠。",
        f"MaRiO 首轮有 {counts['round0_audit_trigger_questions']}/200 题符合几何触发条件、"
        f"{main_group['round0'].get('DISCONNECTED_ABSTAIN', 0)}/200 题坐标系断连。"
        "渲染集的真值位姿从 0/60 补到 60/60，但完整组逐题正误不变。"
        "三套默认完整组均未触发猜测操作拦截；门控生效只在 CPU 定向回归中得到验证。",
        "",
        table(("数据", "条件", "采纳 Patch token/题", "下发复核 token/题", "文本 token/题", "低于 200"), tokens), "",
        "用相应 Qwen tokenizer 计被协调器接收并进入协议检查的 Patch 原文，以及每个接收者实际收到的复核用户提示。"
        "此口径保留被协议丢弃操作的传输成本，排除固定系统指令、图像、网络封包、最终本地场景以及本地丢弃的重试输出。"
        "分母含没有复核的题。200 token 是事后统计阈值，本轮没有硬预算。",
        "",
        "![准确率和通信](accuracy-communication.png)",
        "",
        "## 原包回归与实现限制",
        "",
        "- **短 ID、撤回和派发约束验证通过。** 有效遮挡任务的 12 字符 ID 可以往返紧凑 schema；当前 Agent 可以撤回自己的活动关系，"
        "他人关系和未出现的关系引用被拒绝；未分配回填被拒绝。",
        "- **三态的采纳语义还不完整。** CPU 探针确认 `not_seen`、`uncertain` 会过滤同一 Patch 对未观测目标的直接新增，"
        "但仍立刻关闭任务；缺状态的回填也会关闭，遗漏回填时门控没有触发。协议未校验 `seen` 有对应视觉证据；"
        "自由文本摘要仍会进入状态。多接收者情况中首个否定回填即可关闭任务，之后已经派发的回填仍可入状态。"
        "建议把每个接收者的状态和证据分别记录，再由协调器判定是否取得足够证据，或在预算耗尽后标明未证实。"
        "复核上下文目前还包含接收者的全部本地实体和活动关系，可按任务筛选后加硬预算。",
        "- **18/18 单测通过，原包源码未修改。** 30 题 Mock 跑通六组管线，但完整组 0/30、首轮 `valid_json` 仅 40%；"
        "Mock 预设输出与紧凑离散接口匹配不足，不能用于评估真实视觉准确率。默认 Python 缺 Pillow，换已有评测环境即跑通，无需改包。",
        "",
        "[复现](../../requirements/spatial-crdt-v4-step2.md) · [协议探针](protocol-probes.json) · [环境](runtime.json) · "
        "[VSI 逐题](vsi40-summary.json) · [渲染集逐题](rendered40-summary.json) · [MaRiO 逐题](mario200-summary.json)。"
        "原始调用、题面与图像仅存本地；公开结果提供脱敏的逐题评分、配置、输入哈希和图表。",
    ]
    (root / "report.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
