#!/usr/bin/env python3
"""Summarize the fixed 200-question COSMIC request-first experiment."""

import argparse
from collections import Counter
from statistics import mean
import json
import os
from pathlib import Path

from summarize_cosmic_alignment import jsonl, load_run, score, unique
from summarize_cosmic_crdt_v1 import load_options, paired
from cosmic_loader import COSMIC_TASKS
from request_board import REQUEST_MODES

MODES = (*REQUEST_MODES, "nl_author_one_exchange")
REF = ("nl_author_matched", "board_crdt_aligned", "board_lww_aligned", "single_view")
LABELS = {
    "board_crdt_request": "新 CRDT",
    "board_lww_request": "新 LWW",
    "nl_author_one_exchange": "作者 NL（1 次往返）",
    "nl_author_matched": "作者 NL（最多 2 次往返）",
    "board_crdt_aligned": "旧 CRDT",
    "board_lww_aligned": "旧 LWW",
    "single_view": "单视角",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--manifest", type=Path, default=Path("results/cosmic-crdt-v1-200-20261202/manifest-200.jsonl"))
    p.add_argument("--reference", type=Path, default=Path("results/cosmic-crdt-aligned-200-20261202"))
    a = p.parse_args()
    expected = unique(jsonl(a.manifest))
    sizes = Counter(r["task"] for r in expected.values())
    n = len(expected)
    runs, resources = load_run(a.directory, expected, MODES)
    cfgs = [json.loads(f.read_text()) for root in (a.directory, a.reference)
            for f in sorted(root.glob("shard-*/config.json"))]
    for field in ("model_index_sha256", "data_sources_sha256", "max_image_pixels", "match_manifest_sha256",
                  "transformers", "torch", "decoding"):
        if len({cfg[field] for cfg in cfgs}) != 1:
            raise ValueError(f"Reference uses different {field}")
    for mode in REF:
        runs[mode] = unique([r for f in sorted(a.reference.glob(f"shard-*/traces_{mode}.jsonl")) for r in jsonl(f)])
        if runs[mode].keys() != expected.keys():
            raise ValueError(f"Reference coverage mismatch: {mode}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(resources["model"], local_files_only=True)
    ntok = lambda m: len(tokenizer.encode(m, add_special_tokens=False))
    crdt, lww = (runs[m] for m in REQUEST_MODES)
    audit = Counter()
    turns = {"answerer": [], "helper": [], "fallback": []}
    per_task = {t: Counter() for t in COSMIC_TASKS}
    for sid in expected:
        first, second = crdt[sid], lww[sid]
        c, l = [[(r["role"], r["agent"], r["raw"]) for r in row["calls"] if r["role"] != "final_answer"]
                for row in (first, second)]
        d = first["request_diagnostics"]
        if (c != l or [(r, g) for r, g, _ in c] != [("board_request", "answerer"), ("board_reply", "helper")]
                or d != second["request_diagnostics"] or not d["request_delivered"] or not d["request"]):
            raise ValueError(f"Request or paired messages mismatch: {sid}")
        if not first["order_state_identical"] or first["board_forward"] != first["board_reverse"]:
            raise ValueError(f"CRDT did not converge: {sid}")
        for bucket in (audit, per_task[first["task"]]):
            for name in ("request_delivered", "model_ask_accepted", "reply_accepted", "same_as_accepted",
                         "same_as_rejected", "answerer_obs", "helper_obs"):
                bucket[name] += d[name]
            bucket["json_valid"] += sum(d["json_valid"])
            bucket["patch_valid"] += sum(d["patch_valid"])
            bucket["with_link"] += d["same_as_accepted"] > 0
            bucket["lww_overwrite_rows"] += second["lww_overwrites"] > 0
            bucket["lww_missing_obs"] += first["surviving_obs"] - second["surviving_obs"]
            bucket["lww_broken_links"] += first["rendered_pairs"] - second["rendered_pairs"]
        for (_, agent, raw) in c:
            turns[agent].append(ntok(raw))
        turns["fallback"].append(ntok(d["fallback_text"]))
    options = load_options(expected)
    stats, scored = {}, {}
    for mode, rows in runs.items():
        scored[mode], stats[mode] = score(mode, rows, expected, options, tokenizer)
        if mode in MODES:
            (a.directory / f"scored_{mode}.jsonl").write_text(
                "".join(json.dumps(scored[mode][sid]) + "\n" for sid in sorted(expected)))
        if mode in REQUEST_MODES:
            fallback = [r["request_diagnostics"]["fallback_text"] for r in rows.values()]
            stats[mode]["wire_tokens"] = round(sum(mean(values) for values in turns.values()), 1)
            raw_bytes = [sum(len(c["raw"].encode("utf-8")) for c in r["calls"] if c["role"] != "final_answer")
                         for r in rows.values()]
            stats[mode]["wire_bytes"] = round(mean(b + len(f.encode("utf-8")) for b, f in zip(raw_bytes, fallback)), 1)
    checks = [(REQUEST_MODES[0], REQUEST_MODES[1]), (REQUEST_MODES[0], "board_crdt_aligned"),
              (REQUEST_MODES[0], "nl_author_one_exchange"), (REQUEST_MODES[0], "nl_author_matched")]
    comp = {f"{x} vs {y}": paired(scored[x], scored[y]) for x, y in checks}
    anchors = {sid for sid, ref in expected.items() if ref["task"] == "anchor_recognition"}
    anchor_pairs = {f"{x} vs {y}": paired(*({sid: scored[m][sid] for sid in anchors} for m in (x, y)))
                    for x, y in checks}
    (a.directory / "aggregate.json").write_text(json.dumps({
        "n": n, "per_task": sizes, "resources": resources, "modes": stats, "paired": comp,
        "anchor_paired": anchor_pairs, "diagnostics": audit, "task_diagnostics": per_task,
        "mean_token_breakdown": {k: round(mean(v), 2) for k, v in turns.items()}
    }, indent=2, ensure_ascii=False) + "\n")
    ref = os.path.relpath(a.reference / "report.md", a.directory)
    protocol = os.path.relpath(Path(__file__).resolve().parents[1] / "docs/cosmic-request-board.md", a.directory)
    text = [
        "# COSMIC：Answerer 先提问、Helper 后回复",
        "",
        f"固定 {n} 题，每类 {sizes['anchor_recognition']} 题。使用同一冻结 Qwen3-VL-8B、HF BF16、贪婪解码、"
        f"原评分器和末端提示。[协议及复跑]({protocol}) · [旧实验]({ref})。",
        "",
        "| 方法 | 锚点 | 计数 | 距离 | 方位 | 地图 | 准确率 | 解析失败 | 上传 B/题 | 上传 token/题 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, s in stats.items():
        by = [f"{s['by_task'][t]}/{sizes[t]}" for t in COSMIC_TASKS]
        text.append("| " + " | ".join([LABELS[mode], *by, f"{s['correct']}/{n} ({s['correct']/n:.1%})",
                                        str(s["missing"]), str(s["wire_bytes"]), str(s["wire_tokens"])]) + " |")
    s_new, s_old = (stats[m] for m in (REQUEST_MODES[0], "board_crdt_aligned"))
    saving = 1 - s_new["wire_tokens"] / s_old["wire_tokens"]
    text += [
        "",
        f"- 上传量由 {s_old['wire_tokens']} 降至 {s_new['wire_tokens']} token/题（减少 {saving:.1%}）。"
        f"Answerer / Helper / 回退平均分别为 {mean(turns['answerer']):.1f} / {mean(turns['helper']):.1f} / "
        f"{mean(turns['fallback']):.1f} token。计入失败原文和实际发送的回退 ask，不计下行白板、提示模板、图片或末端答案。",
        f"- Helper 收到白板需求 {audit['request_delivered']}/{n}；模型生成的 ask 通过结构和显式泄露检查 "
        f"{audit['model_ask_accepted']}/{n}，其余使用任务回退；可解析 reply {audit['reply_accepted']}/{n}。"
        f"JSON 可解析 {audit['json_valid']}/{2*n}；结构校验完整 {audit['patch_valid']}/{2*n}。"
        "送达或通过校验不代表问题一定聚焦正确对象，也不代表回复正确。",
        f"- {audit['with_link']}/{n} 题有格式有效的跨视角对应，共 {audit['same_as_accepted']} 条；"
        f"拒绝 {audit['same_as_rejected']} 条无效、重复或冲突的声明。格式有效不代表物理身份已验证。",
        f"- LWW 在 {audit['lww_overwrite_rows']}/{n} 题发生跨代理覆盖，比 CRDT 少保留 "
        f"{audit['lww_missing_obs']} 条观测，少渲染 {audit['lww_broken_links']} 条对应。"
        "被覆盖的观测可能是同一物体的互补描述，也可能是同名不同实例。",
    ]
    for m in REQUEST_MODES:
        s = stats[m]
        text.append(f"- {LABELS[m]}：反序后状态相同 {s['states_match']}/{n}，答案翻转 {s['flips']}/{n}，"
                    f"反序准确率 {s['reverse_correct']}/{n}，正反序平均 {(s['correct']+s['reverse_correct'])/(2*n):.1%}。")
    text += ["", "| 任务 | 模型 ask 通过 | 包含有效 `same_as` 的题 | LWW 覆盖题 |",
             "| --- | ---: | ---: | ---: |"]
    for task in COSMIC_TASKS:
        t = per_task[task]
        text.append(f"| {task} | {t['model_ask_accepted']}/{sizes[task]} | "
                    f"{t['with_link']}/{sizes[task]} | {t['lww_overwrite_rows']}/{sizes[task]} |")
    text += ["", "配对差异（按场景分簇 bootstrap）：", ""]
    for x, y in checks:
        s = comp[f"{x} vs {y}"]
        lo, hi = s["scene_cluster_ci95_pp"]
        text.append(f"- {LABELS[x]} vs {LABELS[y]}：{s['delta_pp']:+.1f} pp（改对 {s['improved']}，改错 "
                    f"{s['regressed']}；95% CI [{lo:+.2f}, {hi:+.2f}] pp）。")
    s = anchor_pairs[f"{REQUEST_MODES[0]} vs board_crdt_aligned"]
    lo, hi = s["scene_cluster_ci95_pp"]
    text.append(f"- 锚点子组：新 CRDT vs 旧 CRDT {s['delta_pp']:+.1f} pp（改对 {s['improved']}，"
                f"改错 {s['regressed']}；95% CI [{lo:+.2f}, {hi:+.2f}] pp）。")
    text += ["", "[机器可读统计](aggregate.json) · [准确率和上传量](accuracy-and-traffic.svg)"]
    (a.directory / "report.md").write_text("\n".join(text) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    modes = (*MODES, *REF)
    labels = ["CRDT request", "LWW request", "Author NL (1)", "Author NL (2 max.)",
              "CRDT previous", "LWW previous", "Single view"]
    colors = ["#21806b", "#c16e22", "#5b83a7", "#4481a6", "#82ae9e", "#d4a27d", "#888888"]
    ax.barh(labels, [100 * stats[m]["correct"] / n for m in modes], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy (%)")
    bx.barh(labels, [stats[m]["wire_tokens"] for m in modes], color=colors)
    bx.invert_yaxis()
    bx.set_xlabel("Uplink tokens per question")
    for panel in (ax, bx):
        panel.grid(axis="x", alpha=.25)
    fig.savefig(a.directory / "accuracy-and-traffic.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
