#!/usr/bin/env python3
"""Audit the matched COSMIC run and its separate author-settings reference."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from statistics import mean

from summarize_cosmic_crdt_v1 import load_options, paired, published_choice
from cosmic_loader import COSMIC_TASKS

MODES = ("single_view", "both_views", "nl_author_matched", "board_lww_r0", "board_crdt_r0",
         "board_lww_aligned", "board_crdt_aligned")


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def unique(rows):
    result = {r["sample_id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate sample ID")
    return result


def load_run(root, expected, modes):
    shards = sorted(root.glob("shard-*"))
    configs = [json.loads((s/"config.json").read_text()) for s in shards]
    if unique([r for c in configs for r in c["plan"]]) != expected:
        raise ValueError("Manifest mismatch")
    if any(set(c["modes"]) != set(modes) for c in configs):
        raise ValueError("Unexpected mode set")
    results = {}
    for mode in modes:
        results[mode] = unique([r for s in shards for r in jsonl(s/f"traces_{mode}.jsonl")])
        if results[mode].keys() != expected.keys():
            raise ValueError(f"Coverage mismatch: {mode}")
    metrics = [json.loads((s/"summary.json").read_text()) for s in shards]
    return results, dict(max_shard_seconds=max(r["wall_seconds"] for r in metrics),
                         max_reserved_mib=max(r["peak_reserved_mib"] for r in metrics),
                         model=configs[0]["model"])


def load_native(root, expected):
    mode = "nl_author_official"
    primary = sorted(root.glob("shard-*"))
    if all((fold/"summary.json").exists() for fold in primary):
        return load_run(root, expected, (mode,))
    # Recovery workers cover a disjoint suffix of one shard. Use the primary
    # shard's saved prefix and validate the partition before counting results.
    tail = sorted((root/"tail").glob("part-*"))
    incomplete = [fold for fold in primary if not (fold/"summary.json").exists()]
    if not tail or len(incomplete) != 1 or not all((fold/"summary.json").exists() for fold in tail):
        raise ValueError("Author reference is not complete")
    cfg = lambda fold: json.loads((fold/"config.json").read_text())
    rows = lambda fold: jsonl(fold/f"traces_{mode}.jsonl")
    retry = incomplete[0]
    source = cfg(retry)
    n_tail = sum(len(cfg(fold)["plan"]) for fold in tail)
    split = len(source["plan"]) - n_tail
    if split < 0:
        raise ValueError("Invalid author recovery prefix")
    ref = unique(source["plan"][split:])
    picked, res = load_run_direct(tail, ref, mode)
    keep = {r["sample_id"] for r in source["plan"][:split]}
    prefix = {r["sample_id"]: r for r in rows(retry) if r["sample_id"] in keep}
    if prefix.keys() != keep:
        raise ValueError("Incomplete author recovery prefix")
    others = [fold for fold in primary if fold != retry]
    other_plan = unique([r for fold in others for r in cfg(fold)["plan"]])
    old, old_res = load_run_direct(others, other_plan, mode)
    if unique(source["plan"] + list(other_plan.values())) != expected:
        raise ValueError("Author recovery does not match the frozen manifest")
    for fold in (*others, *tail):
        other = cfg(fold)
        if any(other[k] != source[k] for k in ("model", "code", "author_source", "max_image_pixels",
                                               "match_manifest_sha256", "native_decoding", "modes")):
            raise ValueError("Author recovery configuration mismatch")
    return {mode: unique([*old.values(), *prefix.values(), *picked.values()])}, dict(
        model=source["model"], recovered_rows=n_tail, batch_sizes=sorted({cfg(f)["batch"] for f in (retry, *others, *tail)}),
        max_shard_seconds=max(res["max_shard_seconds"], old_res["max_shard_seconds"]),
        max_reserved_mib=max(res["max_reserved_mib"], old_res["max_reserved_mib"]))


def load_run_direct(shards, expected, mode):
    cfgs = [json.loads((s/"config.json").read_text()) for s in shards]
    if unique([r for c in cfgs for r in c["plan"]]) != expected:
        raise ValueError("Recovery manifest mismatch")
    rows = unique([r for s in shards for r in jsonl(s/f"traces_{mode}.jsonl")])
    if rows.keys() != expected.keys():
        raise ValueError("Recovery predictions do not cover the manifest")
    ms = [json.loads((s/"summary.json").read_text()) for s in shards]
    return rows, dict(max_shard_seconds=max(x["wall_seconds"] for x in ms),
                      max_reserved_mib=max(x["peak_reserved_mib"] for x in ms))


def option_only(raw, options):
    norm = lambda s: " ".join(s.split()).rstrip(".").casefold()
    txt = re.sub(r"^(answerer agent|helper agent)\s*:\s*", "", raw.strip(), flags=re.I)
    txt = re.sub(r"^<ANSWER>\s*(.*?)\s*</ANSWER>$", r"\1", txt, flags=re.I | re.S)
    allowed = {norm(v) for v in options.values()} | {k.casefold() for k in options}
    allowed |= {norm(f"{k}{sep} {v}") for k, v in options.items() for sep in (".", ")", ":")}
    return norm(txt) in allowed


def score(mode, rows, expected, options, tokenizer):
    scored, stats = {}, Counter()
    uploads, tokens = [], []
    for sid, row in rows.items():
        ref = expected[sid]
        if row["mode"] != mode or row["gt"] != ref["answer"] or any(
            row[k] != ref[k] for k in ("task", "scene_id", "answerer_role", "row_index")
        ):
            raise ValueError(f"Trace metadata mismatch: {mode}/{sid}")
        is_map = row["task"] == "cognitive_mapping"
        final, sent = [], []
        for call in row["calls"]:
            n = 2 + is_map if mode == "both_views" else 1 + (is_map and call.get("agent") != "helper")
            if call["sample_id"] != sid or call["images"] != n:
                raise ValueError(f"Wrong visual access: {mode}/{sid}")
            (final if call["role"] == "final_answer" else sent).append(call["raw"])
        if len(final) not in ((1, 2) if mode.startswith("board_") else (1,)):
            raise ValueError("Unexpected number of final model calls")
        pred = row["pred"] if mode == "nl_author_official" else published_choice(final[0], options[sid])
        if pred and pred not in options[sid]:
            raise ValueError("Invalid parsed option")
        stat = dict(sample_id=sid, scene_id=row["scene_id"], task=row["task"],
                    correct=pred == ref["answer"], pred=pred)
        if mode.startswith("board_"):
            rev = published_choice(final[-1], options[sid])
            stat.update(pred_reverse=rev, order_state_identical=row["order_state_identical"])
            stats["flips"] += pred != rev
            stats["reverse_correct"] += rev == ref["answer"]
            stats["states_match"] += row["order_state_identical"]
            stats["followup"] += row["rounds_used"] > 1
            stats["patch_valid"] += sum(row["patch_parse"])
            stats["patch_total"] += len(row["patch_parse"])
            stats["cross_agent_overwrites"] += row["lww_overwrites"]
        if mode.startswith("nl_"):
            stats["option_only"] += sum(option_only(m, options[sid]) for m in sent)
            stats["empty"] += sum(not m.strip() for m in sent)
            stats["early_stop"] += row.get("early_stop", False)
        scored[sid] = stat
        stats["messages"] += len(sent)
        uploads.append(sum(len(m.encode("utf-8")) for m in sent))
        tokens.append(sum(len(tokenizer.encode(m, add_special_tokens=False)) for m in sent))
    by_task = {t: sum(r["correct"] for r in scored.values() if r["task"] == t) for t in COSMIC_TASKS}
    return scored, dict(stats, correct=sum(by_task.values()), by_task=by_task,
                        missing=sum(not r["pred"] for r in scored.values()),
                        wire_bytes=round(mean(uploads), 1), wire_tokens=round(mean(tokens), 1),
                        mean_comm_calls=round(stats["messages"] / len(rows), 2))


def plot_tradeoffs(out, stats, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")
    styles = [
        ("single_view", "Single view", "#626262", "o", (4, 5)),
        ("nl_author_matched", "Author dialogue (2 rounds max.)", "#2372a1", "D", (4, 6)),
        ("board_lww_r0", "LWW, R0", "#be6b1f", "s", (-4, 6)),
        ("board_crdt_r0", "CRDT, R0", "#20856e", "^", (-4, -11)),
        ("board_lww_aligned", "LWW, full", "#be6b1f", "s", (4, -11)),
        ("board_crdt_aligned", "CRDT, full", "#20856e", "^", (4, 6)),
    ]
    for mode, label, color, marker, offset in styles:
        x, y = stats[mode]["wire_tokens"], 100 * stats[mode]["correct"] / n
        ax.scatter(x, y, color=color, marker=marker, s=41, zorder=3)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", color=color,
                    ha="right" if offset[0] < 0 else "left", fontsize=7.6)
    y_image = 100 * stats["both_views"]["correct"] / n
    ax.axhline(y_image, color="#626262", linestyle=":", linewidth=1.1, label="Both views (receives images)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=False)
    ax.margins(x=.19, y=.24)
    ax.set(xlabel="Generated communication tokens per question", ylabel="Accuracy (%)")
    ax.grid(axis="y", alpha=.25)
    labels = ["LWW, R0", "CRDT, R0", "LWW, full", "CRDT, full"]
    modes = ["board_lww_r0", "board_crdt_r0", "board_lww_aligned", "board_crdt_aligned"]
    for i, mode in enumerate(modes):
        s = stats[mode]
        bx.barh(i-.16, 100*(n-s["states_match"])/n, .28, color="#9471b2",
                label="State changed" if i == 0 else None)
        bx.barh(i+.16, 100*s["flips"]/n, .28, color="#d37637",
                label="Answer changed" if i == 0 else None)
    bx.set(yticks=range(4), yticklabels=labels, xlabel="Changed under reversed arrival order (%)")
    bx.invert_yaxis()
    bx.grid(axis="x", alpha=.25)
    bx.legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.savefig(out/"accuracy-and-order.svg")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("aligned", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("--native", type=Path)
    a = p.parse_args()
    expected = unique(jsonl(a.original/"manifest-200.jsonl"))
    options = load_options(expected)
    runs, resources = load_run(a.aligned, expected, MODES)
    all_res = {"matched": resources}
    if a.native:
        native, res = load_native(a.native, expected)
        runs.update(native)
        all_res["native"] = res
    for sid in expected:
        patches = [{x["agent"]: x["raw"] for x in runs[m][sid]["calls"] if x["role"] == "board_r0"}
                   for m in MODES if m.startswith("board_")]
        if len(patches[0]) != 2 or any(p != patches[0] for p in patches[1:]):
            raise ValueError(f"Unmatched initial messages: {sid}")
    runs["nl_dialogue"] = unique([r for s in sorted(a.original.glob("shard-*"))
                                for r in jsonl(s/"traces_nl_dialogue.jsonl")])
    if runs["nl_dialogue"].keys() != expected.keys():
        raise ValueError("Original dialogue coverage mismatch")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resources["model"], local_files_only=True)
    scored, stats = {}, {}
    for m, rows in runs.items():
        scored[m], stats[m] = score(m, rows, expected, options, tok)
        (a.aligned/f"scored_{m}.jsonl").write_text("".join(
            json.dumps(scored[m][sid])+"\n" for sid in sorted(expected)))
    comparisons = [
        ("nl_author_matched", "nl_dialogue"),
        ("nl_author_matched", "single_view"),
        ("board_crdt_r0", "board_lww_r0"),
        ("board_crdt_aligned", "board_lww_aligned"),
        ("board_crdt_aligned", "nl_author_matched"),
        ("board_crdt_aligned", "single_view"),
    ]
    comp = {f"{first} vs {second}": paired(scored[first], scored[second]) for first, second in comparisons}
    followup = lambda row: tuple(c["raw"] for c in row["calls"] if c["role"] == "board_r1")
    followup_diff = sum(followup(runs["board_crdt_aligned"][sid]) !=
                        followup(runs["board_lww_aligned"][sid]) for sid in expected)
    per_task = Counter(r["task"] for r in expected.values())
    n = len(expected)
    payload = dict(n=n, per_task=per_task, resources=all_res, modes=stats, pairs=comp,
                   different_followup_rows=followup_diff)
    (a.aligned/"aggregate.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    table = ["| 方法 | 锚点 | 计数 | 距离 | 方向 | 地图 | 准确率 | 解析失败 | 上传 B/题 | 上传文本 token/题 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    native_table = table.copy()
    for m, s in stats.items():
        cells = [f"{s['by_task'][t]}/{per_task[t]}" for t in COSMIC_TASKS]
        (native_table if m == "nl_author_official" else table).append(
            "| " + " | ".join([m, *cells, f"{s['correct']}/{n} ({s['correct']/n:.1%})",
                              str(s["missing"]), str(s["wire_bytes"]), str(s["wire_tokens"])]) + " |")
    notes = []
    for label, pstats in comp.items():
        lo, hi = pstats["scene_cluster_ci95_pp"]
        notes.append(f"- {label}：{pstats['delta_pp']:+.1f} pp（改对 {pstats['improved']} / 改错 "
                     f"{pstats['regressed']}；按场景分簇 95% CI [{lo:+.2f}, {hi:+.2f}] pp）。")
    for m in ("nl_dialogue", "nl_author_matched", "nl_author_official"):
        if m in stats:
            s = stats[m]
            notes.append(f"- {m}：只报选项 {s.get('option_only', 0)}/{s['messages']} 条；"
                         f"空消息 {s.get('empty', 0)} 条；平均 {s['mean_comm_calls']} 条/题。"
                         "该检查不衡量描述是否符合图像。")
    for m in MODES:
        if m.startswith("board_"):
            s = stats[m]
            average_order = (s["correct"] + s["reverse_correct"]) / (2*n)
            notes.append(f"- {m}：反序后状态相同 {s['states_match']}/{n}，答案翻转 {s['flips']}/{n}；"
                         f"反序答对 {s['reverse_correct']}/{n}，正反序平均 {average_order:.1%}；"
                         f"触发复核 {s['followup']}/{n}。")
    notes.append(f"- 完整 Board 两组首轮 Patch 逐题相同，但后续更新在 {followup_diff}/{n} 题不同；"
                 "首轮对照关闭了这项变化。")
    artifact_links = "[机器可读统计](aggregate.json) · [准确率和顺序敏感性图](accuracy-and-order.svg)"
    if a.native:
        artifact_links += f" · [作者长对话原始分片]({os.path.relpath(a.native, a.aligned)})"
    native_section = (["### 作者长对话参考", "",
                       "作者脚本的长对话预算、提前结束和原生评分。本地采用 HF BF16 后端。", "",
                       *native_table, ""] if a.native else [])
    if a.native and all_res["native"].get("recovered_rows"):
        recovered = all_res["native"]["recovered_rows"]
        native_section += [f"一个分片的较大推理批次因显存不足退出；该分片保留已完成的前缀，"
                           f"其余 {recovered} 题用单题推理补跑。同题覆盖与模型、作者源码摘要一致。", ""]
    protocol = Path(__file__).resolve().parents[1]/"docs/cosmic-alignment.md"
    report = ["# COSMIC：公平性审计与 200 题复测", "",
              f"五类共 {n} 题，固定为 [旧实验题表]({os.path.relpath(a.original/'manifest-200.jsonl', a.aligned)})。"
              f"同一冻结 Qwen3-VL-8B；[协议、源码和复跑命令]({os.path.relpath(protocol, a.aligned)})。", "",
              *table, "",
              "旧 nl_dialogue 仅作为故障诊断；nl_author_matched 用作者提示词和对话状态机，"
              "按两轮预算运行，改用各对齐组共享的最终作答。双图组收到队友原图，0 字节表示没有文字上传。", "",
              *native_section,
              *notes, "", "通信统计为生成文本（不含聊天模板、图片、下行广播和重传）。", "",
              artifact_links]
    (a.aligned/"report.md").write_text("\n".join(report)+"\n")
    plot_tradeoffs(a.aligned, stats, n)
    print("\n".join(table))
    if a.native:
        print("\n" + "\n".join(native_table))


if __name__ == "__main__":
    main()
