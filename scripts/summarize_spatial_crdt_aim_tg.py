#!/usr/bin/env python3
"""Check the new private-view baseline and compare with the saved six-group campaign."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import sys

from run_spatial_crdt_aim_tg import MODE, ROUNDS, digest, normalize, pack, schema
from summarize_spatial_crdt_v4_fair import pair

NAMES = dict(single_view="Single-View", nl_debate="NL Debate", commcp_gate="CommCP-style Gate",
             lww_overwrite="LWW", spatial_crdt_full="SpatialCRDT Full", centralized_concat="全图拼接",
             crdt_raw="CRDT Raw", aim_fixed_tg="AIM-style T+G")
CASES = {"egoteam-2": "EgoTeam 2 机", "egoteam-3": "EgoTeam 3 机",
         "egoteam-4": "EgoTeam 4 机", "rendered40": "Rendered-GT"}


def assess(row, sample, tokenizer):
    from jsonschema import Draft7Validator
    from spatial_crdt.coordinator import extract_mcq_letter_strict
    assert row["mode"] == MODE and row["ground_truth"] == sample.answer
    assert row["correct"] == (row["predicted_answer"] == sample.answer)
    agents = sample.agents
    assert len(row["calls"]) == ROUNDS*len(agents)+1
    latest, stats = {}, Counter()
    v = Draft7Validator(schema(sample.options)["schema"])
    for i,c in enumerate(row["calls"][:-1]):
        agent = agents[i % len(agents)]
        assert c["role"]=="tg_turn" and c["agent"]==agent.agent_id and c["round"]==i//len(agents)
        assert c["images"]==agent.image_paths
        peers = {a:p for a,p in latest.items() if a != agent.agent_id}
        assert c["context"] == peers and f"each graph local to its sender: {pack(peers)}\n" in c["user_prompt"]
        if peers:
            stats["context_tokens"] += tokenizer(pack(peers))
        parsed = normalize(c["raw"], v)
        assert c["artifact"] == parsed and c["wire"] == (pack({agent.agent_id:parsed}) if parsed is not None else "")
        stats["turns"] += 1
        stats["valid_turns"] += parsed is not None
        if parsed is not None:
            latest[agent.agent_id] = parsed
            stats["upload_tokens"] += tokenizer(c["wire"])
            stats["upload_bytes"] += len(c["wire"].encode())
            stats["node_count"] += len(parsed["graph"]["objects"])
            stats["edge_count"] += len(parsed["graph"]["relationships"])
            stats["nonempty_graphs"] += bool(parsed["graph"]["objects"])
    final = row["calls"][-1]
    assert final["role"] == "final_answer" and final["agent"] == agents[0].agent_id and final["images"] == agents[0].image_paths
    assert final["context"] == latest and f"Latest T+G reports: {pack(latest)}\n" in final["user_prompt"]
    assert row["predicted_answer"] == extract_mcq_letter_strict(final["raw"], sorted(sample.options))
    assert row["missing_answer"] == (row["predicted_answer"] is None)
    if latest:
        stats["context_tokens"] += tokenizer(pack(latest))
    return dict(stats, upload_tokens=stats["upload_tokens"], correct=row["correct"], missing=row["missing_answer"],
                sample_id=row["sample_id"], answer=row["predicted_answer"], gold=row["ground_truth"], category=row["category"])


def run(root, prior, source):
    sys.path.insert(0, str(source.resolve()))
    from spatial_crdt.datasets import load_mario_jsonl
    from tokenizers import Tokenizer
    original = json.loads((prior/"summary.json").read_text())["results"]
    with (prior/"per-question.tsv").open() as f:
        reference = list(csv.DictReader(f, delimiter="\t"))
    paired_to = ("spatial_crdt_full","crdt_raw","nl_debate","lww_overwrite","commcp_gate","single_view","centralized_concat")
    all_rows, results = [], {}
    for case in CASES:
        d = root/case
        cfg = json.loads((d/"config.json").read_text())
        old = json.loads((prior/case/"shard-0/config.json").read_text())
        for k in ("manifest_sha256","model_config_sha256","source_sha256","versions","hf_schema_batch","backend_sha256"):
            assert cfg[k] == old[k], (case,k)
        assert cfg["manifest_sha256"] == digest(cfg["manifest"]) and cfg["runner_sha256"] == digest(Path(__file__).with_name("run_spatial_crdt_aim_tg.py"))
        tokfile = Path(cfg["model"])/"tokenizer.json"
        assert digest(tokfile) == cfg["model_config_sha256"]["tokenizer.json"]
        tok = Tokenizer.from_file(str(tokfile))
        tokens = lru_cache(maxsize=3072)(lambda s: len(tok.encode(s, add_special_tokens=False).ids))
        samples = load_mario_jsonl(cfg["manifest"], dataset_name=cfg["dataset"])
        rows = [json.loads(l) for l in (d/"traces.jsonl").read_text().splitlines()]
        assert [r["sample_id"] for r in rows] == old["sample_ids"] == [s.sample_id for s in samples]
        assert len(rows) == json.loads((d/"done.json").read_text())["rows"]
        by_id = {r["sample_id"]: assess(r,s,tokens) for r,s in zip(rows,samples)}
        all_rows.extend(dict(case=case, **r) for r in by_id.values())
        cost = sorted(r["upload_tokens"] for r in by_id.values())
        tally = Counter()
        for r in by_id.values():
            tally.update({k:v for k,v in r.items() if isinstance(v, (bool,int))})
        g = dict(tally, n=len(rows), mean_upload_tokens=mean(cost),
                 median_upload_tokens=median(cost), p90_upload_tokens=cost[ceil(.9*len(cost))-1],
                 upload_at_most_300=sum(t<=300 for t in cost), mean_context_tokens=tally["context_tokens"]/len(rows))
        comparisons = {}
        for mode in paired_to:
            baseline = {x["sample_id"]:dict(correct=x["correct"]=="True", upload_tokens=int(x["upload_tokens"]), gold=x["gold"])
                        for x in reference if x["case"]==case and x["mode"]==mode}
            assert baseline.keys() == by_id.keys() and all(r["gold"]==baseline[sid]["gold"] for sid,r in by_id.items())
            comparisons[mode] = pair(by_id, baseline)
        results[case] = dict(aim=g, baseline=original[case]["groups"], paired=comparisons)
    (root/"summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n")
    fields = ["case","sample_id","category","answer","gold","correct","missing","upload_tokens","upload_bytes",
              "context_tokens","turns","valid_turns","node_count","edge_count","nonempty_graphs"]
    with (root/"per-question.tsv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)
    return results


def report(root, result):
    lines = ["# AIM-style T+G 补测",
             "",
             "作者的 T+G 固定组合发送自然语言理由和对象/属性/关系图。参考 [AIM 作者仓库](https://github.com/Fanwei100/AIM/tree/fc031b0) 和 [论文](https://openreview.net/forum?id=RGMuCsE9Er)。这里把信息隔离到各台机器人：每轮先由锚点提出答案，其余代理用各自图像核对；两轮中读取各同事最新消息，最终裁判只看锚点图及最新 T+G 消息。沿用原实验的 Qwen3-VL-8B-Instruct、图片清单、选项及末端 JSON 格式。固定 T+G 不包含作者训练的路由器、可交换图像的 X 通道或每轮裁判设置。", "",
             "对象图上限为 6 节点、8 条关系；删除引用不存在节点的边，不跨视图合并或审计。使用语法约束、单次调用最多 512 生成 token；NL 基线单次最多 256。两者同为两轮，T+G/文本的长度与历史保留策略不同，不能把差异完全归因于图。", ""]

    def table(headers, rows):
        lines.extend("| "+" | ".join(map(str,x))+" |" for x in (headers, ["---"]*len(headers), *rows))
        lines.append("")

    def acc(x):
        return f"{x['correct']}/{x['n']}"

    def upload(x):
        return f"{x['mean_upload_tokens']:.1f}"

    table(["模式","指标",*CASES.values()], [[NAMES[m],label,*[
        stat(r["aim"] if m==MODE else r["baseline"][m]) if m!="centralized_concat" or label=="答对" else "图像"
        for r in result.values()]] for m in NAMES for label,stat in (("答对",acc),("平均上传 token",upload))])
    a = [r["aim"] for r in result.values()]
    ratios = [r["aim"]["mean_upload_tokens"]/r["baseline"]["spatial_crdt_full"]["mean_upload_tokens"] for r in result.values()]
    lines += [f"四个配置共核验 {sum(g['n'] for g in a)} 次题目级推理及 {sum(g['turns'] for g in a)} 条发言。T+G 平均上传量是 SpatialCRDT Full 的 {min(ratios):.2f}–{max(ratios):.2f} 倍。以下赢/输分别指仅 AIM 答对、仅对照组答对的题数。", ""]
    table(["AIM 相对基线（赢/输）",*CASES.values()], [[NAMES[m],*[f"{r['paired'][m]['wins']}/{r['paired'][m]['losses']}" for r in result.values()]]
                                                       for m in next(iter(result.values()))["paired"]])
    table(["核验","合法输出/发言","非空图/发言","未作答","上传 P90","≤300 token 题数","重复上下文 token/题"], [
        [CASES[k],f"{g['valid_turns']}/{g['turns']}",f"{g['nonempty_graphs']}/{g['turns']}",g["missing"],
         g["p90_upload_tokens"],f"{g['upload_at_most_300']}/{g['n']}",f"{g['mean_context_tokens']:.1f}"]
         for k,r in result.items() for g in [r["aim"]]])
    lines += ["EgoTeam 三种规模是同一批 16 题；Rendered-GT 为 40 个本地渲染场景。每题上传量用同一 Qwen 分词器统计消息文本，包含发送者标签；历史消息重复输入成本另记。相对比较沿用上轮保存的逐题结果。首次启动时系统 Jinja2 覆盖了虚拟环境版本，未产生任何预测；隔离依赖后重跑，失败报告保存在本地 attempt-01-env-conflict/。", "",
              "[准确率–上传量图](aim-vs-baselines.svg) · [逐题结果](per-question.tsv) · [汇总](summary.json) · [复现命令](../../requirements/spatial-crdt-aim-tg.md) · [上轮六组基线](../spatial-crdt-v4-fair-baselines-20261201/report.md)"]
    (root/"report.md").write_text("\n".join(lines)+"\n")


def plot(root, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    display = ((MODE, "#d14d2b", "D"), ("spatial_crdt_full", "#175bb5", "*"),
               ("crdt_raw", "#a16f32", "s"), ("nl_debate", "#8258a4", "o"),
               ("lww_overwrite", "#205a4a", "P"), ("commcp_gate", "#42a587", "v"))
    fig, axs = plt.subplots(2, 2, figsize=(9.4, 6.5), sharex=True, sharey=True)
    for ax, title, r in zip(axs.flat, ("EgoTeam (2 agents)", "EgoTeam (3 agents)", "EgoTeam (4 agents)", "Rendered-GT"), result.values()):
        b = r["baseline"]["centralized_concat"]
        ax.axhline(b["correct"]/b["n"], color="#595959", lw=1, linestyle="--", alpha=.65)
        ax.axvline(300, color="#a0a0a0", lw=1, linestyle=":")
        for mode, color, marker in display:
            g = r["aim"] if mode==MODE else r["baseline"][mode]
            ax.scatter(g["mean_upload_tokens"], g["correct"]/g["n"], marker=marker, c=color,
                       zorder=3 if mode==MODE else 2, s=56, linewidths=.55, edgecolor="white")
        ax.set_title(title)
        ax.set_ylim(-.025, .84)
        ax.set_xlim(left=-30)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
    handles = [Line2D([0], [0], marker=s, linestyle="None", color=c, label=NAMES[m]) for m,c,s in display]
    handles.append(Line2D([0], [0], linestyle="--", color="#595959", label="Centralized Concat"))
    fig.legend(handles=handles, ncol=4, loc="upper center", frameon=False)
    fig.supxlabel("Mean upload text tokens per question")
    fig.supylabel("Exact multiple-choice accuracy")
    fig.subplots_adjust(top=.83,bottom=.12,left=.10,hspace=.28)
    fig.savefig(root/"aim-vs-baselines.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=Path("results/spatial-crdt-v4-fair-baselines-20261201"))
    p.add_argument("--source", type=Path, default=Path("evaluation/spatial_crdt_v4_step2"))
    a=p.parse_args()
    results = run(a.root,a.prior,a.source)
    report(a.root,results)
    plot(a.root,results)
    for case,r in results.items():
        print(case,r["aim"])


if __name__ == "__main__":
    main()
