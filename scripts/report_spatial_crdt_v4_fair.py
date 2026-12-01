#!/usr/bin/env python3
"""Render the six-group report and accuracy/upload plot from validated summaries."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from summarize_spatial_crdt_v4_fair import MODES

LABEL = dict(zip(MODES, ("Single-View", "RoCo-style NL Debate", "CommCP-style Gate",
                          "Naive LWW-Overwrite", "SpatialCRDT Full", "Centralized Concat", "CRDT Raw")))
CASE = {"egoteam-2":"EgoTeam · 2 机", "egoteam-3":"EgoTeam · 3 机", "egoteam-4":"EgoTeam · 4 机", "rendered40":"Rendered-GT"}
TITLE = dict(zip(CASE, ("EgoTeam: 2 agents", "EgoTeam: 3 agents", "EgoTeam: 4 agents", "Rendered-GT")))
COLOR = dict(zip(MODES, ("#656d7a", "#9256a6", "#2a9d8f", "#f29739", "#175bb5", "#444444", "#ab663d")))
MARKER = dict(zip(MODES, ("o", "D", "v", "P", "*", "-", "s")))


def pct(n, d):
    return f"{100*n/d:.1f}%" if d else "—"


def calibration_stats(cal):
    counts = Counter()
    for x in cal["scores"]:
        if x["split"] == "calibration":
            continue
        relevant = x["gold"] in "AB"
        keep = x["pred"] in cal["thresholds"] and x["prob"] >= cal["thresholds"][x["pred"]]
        counts.update(n=1, correct=x["gold"]==x["pred"], positive=relevant, accepted=keep, true_accepted=relevant and keep)
    return counts


def report(root, results, rows):
    lines = ["# SpatialCRDT v4：六组冻结模型对照", "",
             "冻结 Qwen3-VL-8B-Instruct，4 张 RTX 4090 并行，每进程一张。EgoTeam 来自 8 条 Habitat 四机轨迹的 16 道作者原题，使用查询前及查询时的同步 RGB（每路最多三帧）。同一题的 2、3、4 机输入逐层增加旁观相机，仍来自同一批四机轨迹。此前为控制下载带宽优先选择较小视频；没有评测完整仿真集或实机集。Rendered-GT 有 40 道本地渲染题（2/3 机各 20 题），采用同样的无外参设置，真值只用于离线评分。", "",
             "下面报告正确题数/总题数（准确率）。EgoTeam 三列是同一批题，不合成 48 道独立题。CRDT Raw 是额外机制诊断。", ""]

    def table(headers, data):
        lines.extend("| " + " | ".join(map(str, x)) + " |" for x in (headers, ["---"] * len(headers), *data))
        lines.append("")

    def grid(metric):
        table(["方法", *map(CASE.get, results)], [[LABEL[m]] + [metric(m,r["groups"][m]) for r in results.values()] for m in MODES])

    grid(lambda m,g: f"{g['correct']}/{g['n']} ({pct(g['correct'], g['n'])})")
    lines += ["## 同题对照", "",
              "赢/输为左侧方法相对于右侧方法独自答对/独自答错的题数。p 为双侧精确 McNemar，未作多重比较；EgoTeam 同一个轨迹上有两道题，p 只能作描述性参考。Raw–LWW 比较保留多值与覆盖；Full–Raw 衡量初审状态与按需复核的合计作用。", ""]
    for case, r in results.items():
        lines += [f"**{CASE[case]}**", ""]
        table(["左侧 / 右侧", "赢/输", "准确率差（百分点）", "p"], [
            [" / ".join(map(LABEL.get, k.split(" vs "))), f"{v['wins']}/{v['losses']}",
             f"{v['delta_pp']:+.2f}", f"{v['mcnemar_p_unadjusted']:.3f}"] for k,v in r["paired"].items()])
        f = r["groups"]["spatial_crdt_full"]
        raw = {x["sample_id"]:x["correct"] == "True" for x in rows if x["case"]==case and x["mode"]=="crdt_raw"}
        flips = Counter()
        for x in rows:
            if x["case"] == case and x["mode"] == "spatial_crdt_full" and x["repaired"] == "True":
                flips[(raw[x["sample_id"]], x["correct"]=="True")] += 1
        lines += [f"Full 实际发出 Round-1 复核：{f['repaired']}/{f['n']} 题；其中相对 Raw 改对 {flips[False,True]}、改错 {flips[True,False]}，共发出 {f['occlusion_dispatched']} 个去重的遮挡请求。初审状态："+ "、".join(f"{k}={v}" for k,v in f["audit_status"].items())+"。", ""]
    lines += ["## 通信及约束核验", "",
              "上传按冻结模型分词器计算，统计每路代理实际选中的 JSON Patch 或已发布自然语言（含锚点代理的发布和发言标签）。重试时未发送的无效输出不计。上传不含多播副本、上下文重放及复核下发，后两项另列。全图参照只报队友图像文件体积，不换算文本 token。", ""]
    grid(lambda m,g: (f"{g['counts']['peer_image_bytes']/g['n']/1024:.1f} KiB 图像" if m=="centralized_concat"
                      else f"{g['mean_upload_tokens']:.1f} / {g['median_upload_tokens']:.1f} / {g['p90_upload_tokens']}（{g['upload_at_most_300']}/{g['n']}）"))
    lines += ["上传量格式：均值 / 中位数 / P90（≤300 token 的题数 / 总数）。NL 重放包含每次模型调用重复输入的对话；Full 下发按首次复核调用中的用户提示计算。两列都是逻辑成本，各自不等同于网络抓包。", ""]
    extra, diag = [], []
    for case, r in results.items():
        groups = r["groups"]
        f, l, g, nl = (groups[m] for m in ("spatial_crdt_full","lww_overwrite","commcp_gate","nl_debate"))
        n, fc, lc, gc, nc = f["n"], f["counts"], l["counts"], g["counts"], nl["counts"]
        extra.append([CASE[case], f"{nc.get('nl_transcript_context_tokens',0)/n:.1f}",
                      f"{fc.get('repair_request_tokens',0)/n:.1f}", f"{fc.get('round0_audit_trigger_questions',0)}/{n}",
                      f"{fc['patch_round0_selected_schema_ok']}/{fc['patch_round0_selected']}",
                      f"{fc.get('patch_repair_selected_schema_ok',0)}/{fc.get('patch_repair_selected',0)}"])
        agents = sum(int(x["n_agents"]) for x in rows if x["case"]==case and x["mode"]=="commcp_gate")
        diag.append([CASE[case], f"{lc.get('entity_overwrites',0)} / {lc.get('relation_overwrites',0)}",
                     f"{lc.get('entity_slots_changed_under_reverse',0)} / {lc.get('relation_slots_changed_under_reverse',0)}",
                     f"{gc.get('gate_entities_sent',0)}/{gc.get('gate_candidates',0)}", f"{gc.get('gate_empty_uploads',0)}/{agents}"])
    table(["场景", "NL 重放 token/题", "Full 下发 token/题", "初审失败或证据不足", "Round-0 选中 Patch 合法", "Round-1 选中 Patch 合法"], extra)
    table(["场景", "LWW 覆盖（实体/关系）", "反序更换赢家（实体/关系）", "门控发送实体/候选", "门控空上传/智能体"], diag)
    cal = json.loads((root/"commcp-qwen-calibration.json").read_text())
    cc = calibration_stats(cal)
    traces = sum(r["image_inventory_checked"] for r in results.values())
    matched = sum(r["same_round0_checked"] for r in results.values())
    missing = sum(g["missing"] for r in results.values() for g in r["groups"].values())
    lines += [f"- 已核对 {traces} 条轨迹的图像归属：仅全图拼接的最终回答读取队友图像。其他组的最终回答只读锚点图；局部感知和复核只读发言者视图。",
              f"- 已核对 {matched} 个题目-配置：Raw、LWW 与 Full 收到同一份 Round-0 Patch；门控使用同一候选。严格抽取发现 {missing} 次未作答，全部计错。",
              "- LWW 复用共享地标匹配和状态序列化，对实体/关系键按到达顺序覆盖。关系键区分相机参考系与谓词族，不做冲突审计。主表使用固定代理到达顺序；反序诊断只重放状态，未重新调用末端模型。",
              "- CommCP 门控端只根据题面和对象名打分，只传保留实体及端点都过门槛的关系，不上传自由摘要。它是单阶段 QA 适配，与原论文导航栈不同，不声称对测试分布有保形覆盖保证。",
              f"- 96 条独立校准对拟合 A/B 门槛分别为 {cal['thresholds']['A']:.8g} 和 {cal['thresholds']['B']:.8g}（float32 softmax 饱和）。另 {cc['n']} 条独立对象诊断的四类准确率为 {pct(cc['correct'],cc['n'])}，门控保留 {cc['accepted']} 条，其中正类 {cc['true_accepted']} 条（标注正类共 {cc['positive']} 条）。该门控过于保守时，结果解释仅限本设定。",
              "- NL 是 RoCo 风格的两轮顺序文本讨论。全图拼接是用同一冻结模型跑出的参考点，不是准确率上界。", ""]
    if "rendered40" in results:
        lines += ["## Rendered-GT 几何核验", ""]
        geom = []
        for m in ("crdt_raw","spatial_crdt_full"):
            c = results["rendered40"]["groups"][m]["geometry"]
            def frac(a,b):
                return f"{int(c.get(a,0))}/{int(c.get(b,0))}"
            geom.append([LABEL[m], frac("entity_matched","entity_expected"), frac("bearing_hit","bearing_evaluated"), frac("pose_evaluated","pose_expected")])
        table(["模式", "匹配地标/GT", "方位正确/可评估", "位姿可评估/队友 GT 位姿"], geom)
        lines += ["几何核验只覆盖协调器记录的结构化状态；方位仅在地标匹配且可投到锚点参考系时计分。合法 JSON 和模型自报 seen 都不当作事实核验。本轮用少量场景作配对试点，无权据此声称总体幻觉率下降或多机规模泛化。", ""]
    lines += ["## 补充切分", "", "每格为正确题数/总题数；仅用于定位失误类型，不单独作显著性解释。", ""]
    breakdown = []
    for case in results:
        by_category = {}
        for x in rows:
            if x["case"] == case:
                by_category.setdefault(x["category"], {}).setdefault(x["mode"], []).append(x["correct"] == "True")
        for category, groups in sorted(by_category.items()):
            breakdown.append([CASE[case], category, *(f"{sum(groups[m])}/{len(groups[m])}" for m in MODES)])
    table(["场景","题型",*map(LABEL.get,MODES)], breakdown)
    lines += ["## 文件", "",
              "- [准确率与上传量图](accuracy-vs-upload.svg) · [逐题表](per-question.tsv) · [统计 JSON](summary.json) · [校准记录](commcp-qwen-calibration.json)",
              "- 各分片保存调用轨迹、配置和源码 SHA-256；GPU 日志在 logs/。",
              "- [复现实验](../../requirements/spatial-crdt-v4-fair.md)"]
    (root/"report.md").write_text("\n".join(lines)+"\n")


def plot(root, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2), sharex=True, sharey=True)
    ymax = max(g["correct"]/g["n"] for r in results.values() for g in r["groups"].values())
    for ax, (case, r) in zip(axes.flat, results.items()):
        g = r["groups"]
        y = {m:v["correct"]/v["n"] for m,v in g.items()}
        ax.axhline(y["centralized_concat"], color=COLOR["centralized_concat"], ls="--", lw=1)
        ax.axvline(300, color="#c4c7cd", ls=":", lw=1)
        for m in MODES:
            if m != "centralized_concat":
                ax.scatter(g[m]["mean_upload_tokens"], y[m], color=COLOR[m], marker=MARKER[m],
                           s=135 if m=="spatial_crdt_full" else 54, edgecolors="white", linewidths=.65, zorder=3)
        ax.set_title(TITLE[case])
        ax.grid(axis="y", alpha=.2)
        ax.set_ylim(-.02, min(1.02, max(.75, ymax+.1)))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.supxlabel("Mean transmitted text tokens per question (Qwen tokenizer)")
    fig.supylabel("Exact multiple-choice accuracy")
    handles = [Line2D([0], [0], color=COLOR[m], linestyle="--" if m=="centralized_concat" else "None",
               marker=None if m=="centralized_concat" else MARKER[m], label=LABEL[m]) for m in MODES]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.11, bottom=.10, top=.85, hspace=.32, wspace=.17)
    fig.savefig(root/"accuracy-vs-upload.svg", bbox_inches="tight")
    fig.savefig(root/"accuracy-vs-upload.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    r = p.parse_args().root
    results = json.loads((r/"summary.json").read_text())["results"]
    with (r/"per-question.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    report(r, results, rows)
    plot(r, results)
