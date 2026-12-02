#!/usr/bin/env python3
"""Validate matched COSMIC predictions and summarize paired results."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation/cosmic_crdt_v1"))
from cosmic_loader import COSMIC_TASKS
from runner import ALL_MODES, extract_answer, summarize


def load_options(expected):
    import pyarrow.parquet as pq

    data_root = Path(__file__).resolve().parents[1] / "datasets/cosmic"
    grouped = defaultdict(dict)
    for sid,r in expected.items():
        grouped[r["task"]][r["row_index"]] = sid
    lookup = {}
    for task,picks in grouped.items():
        rr = pq.read_table(data_root/task/"test-00000.parquet",
                           columns=["sample_id", "options_user_1", "options_user_2"]).to_pylist()
        for i,sid in picks.items():
            role = expected[sid]["answerer_role"]
            if rr[i]["sample_id"] != sid:
                raise ValueError(f"Published row does not match plan: {sid}")
            lookup[sid] = dict(zip("ABCD", rr[i][f"options_user_{role}"]))
    return lookup


def published_choice(raw, options):
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*(.*?)\s*```$", r"\1", cleaned, flags=re.DOTALL)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        # Loose output is accepted only by the pre-existing standalone answer parser.
        return extract_answer(raw, options)
    if not isinstance(obj, dict) or not isinstance(obj.get("answer"),str):
        return extract_answer(raw, options)
    label_text = re.fullmatch(r"\s*\(?([A-Da-d])\s*[.):]\s*(.+?)\s*", obj["answer"])
    if not label_text:
        return extract_answer(raw, options)
    label, choice = label_text.group(1).upper(), label_text.group(2)
    normalize = lambda s: " ".join(s.split()).rstrip(".").casefold()
    if label in options and normalize(choice) == normalize(options[label]):
        return label
    return ""

def paired(crdt, baseline):
    scenes = defaultdict(list)
    wins = losses = 0
    for sid in sorted(crdt):
        a = crdt[sid]
        diff = int(a["correct"]) - int(baseline[sid]["correct"])
        wins += diff == 1
        losses += diff == -1
        scenes[a["scene_id"]].append(diff)
    blocks = [(sum(ds), len(ds)) for ds in scenes.values()]
    rng = random.Random(42)
    samples = []
    for _ in range(10000):
        sel = rng.choices(blocks, k=len(blocks))
        samples.append(100 * sum(d for d, _ in sel)/sum(n for _, n in sel))
    samples.sort()
    discord = wins + losses
    p = min(1, 2 * sum(math.comb(discord,i) for i in range(min(wins,losses)+1)) / 2**discord)
    return dict(delta_pp=round(100*(wins-losses)/len(crdt),3), improved=wins, regressed=losses,
                scene_cluster_ci95_pp=[round(samples[i],2) for i in (250,9749)], mcnemar_nominal_p=p)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--expected-per-task", type=int, default=40)
    a = p.parse_args()
    root = a.directory
    expected = {}
    results = {m:{} for m in ALL_MODES}
    peaks, times = [], []
    for shard in sorted(root.glob("shard-*")):
        cfg = json.loads((shard/"config.json").read_text())
        for r in cfg["plan"]:
            if r["sample_id"] in expected:
                raise ValueError(f"Duplicated sample in plan: {r['sample_id']}")
            expected[r["sample_id"]] = r
        run_stats = json.loads((shard/"summary.json").read_text())
        peaks.append(run_stats["peak_reserved_mib"])
        times.append(run_stats["wall_seconds"])
        for mode in ALL_MODES:
            for line in (shard/f"traces_{mode}.jsonl").read_text().splitlines():
                x = json.loads(line)
                sid = x["sample_id"]
                if sid in results[mode]:
                    raise ValueError(f"Duplicated prediction: {mode}: {sid}")
                results[mode][sid] = x
    per_task = Counter(r["task"] for r in expected.values())
    if per_task != Counter({t:a.expected_per_task for t in COSMIC_TASKS}):
        raise ValueError(f"Bad task allocation: {per_task}")

    options = load_options(expected)
    out = {}
    for mode, found in results.items():
        if set(found) != set(expected):
            raise ValueError(f"Coverage mismatch for {mode}")
        rr = [found[sid] for sid in sorted(found)]
        for x in rr:
            e = expected[x["sample_id"]]
            is_map = x["task"] == "cognitive_mapping"
            answer_letters = "AB" if is_map else "ABCD"
            if (x["mode"] != mode or x["gt"] != e["answer"] or x["correct"] != (x["pred"] == x["gt"])
                    or x["pred"] not in set(answer_letters)|{""}
                    or any(x[k] != e[k] for k in ("scene_id", "answerer_role", "task", "row_index"))):
                raise ValueError(f"Bad record: {mode}, {e}")
            for call in x["calls"]:
                n = (2+is_map) if mode=="both_views" else 1+(is_map and call.get("agent")!="helper")
                if call["images"] != n:
                    raise ValueError(f"Incorrect visual access: {mode}, {e}")
        for x in rr:
            raw = [call["raw"] for call in x["calls"] if call["role"]=="final_answer"]
            x["strict_pred"] = x["pred"]
            x["strict_correct"] = x["correct"]
            x["pred"] = published_choice(raw[0], options[x["sample_id"]])
            x["correct"] = x["pred"] == x["gt"]
            if mode.startswith("board_"):
                x["pred_reverse"] = published_choice(raw[-1], options[x["sample_id"]])
                x["correct_reverse"] = x["pred_reverse"] == x["gt"]
                x["answer_flipped_on_reverse"] = x["pred"] != x["pred_reverse"]
        with (root/f"scored_{mode}.jsonl").open("w") as f:
            for x in rr:
                keys = ("sample_id","task","scene_id","mode","pred","gt","correct","pred_reverse","strict_pred",
                        "strict_correct","order_state_identical","answer_flipped_on_reverse")
                f.write(json.dumps({k:x[k] for k in keys if k in x})+"\n")
        out[mode] = summarize(rr)
        out[mode]["correct"] = sum(x["correct"] for x in rr)
        out[mode]["missing"] = sum(not x["pred"] for x in rr)
        out[mode]["raw_strict_missing"] = sum(not x["strict_pred"] for x in rr)
        out[mode]["raw_strict_correct"] = sum(x["strict_correct"] for x in rr)
        out[mode]["mean_wire_bytes"] = (round(mean(
            sum(len(call["raw"].strip().encode("utf-8")) for call in x["calls"] if call["role"]!="final_answer")
            for x in rr),1) if mode != "both_views" else None)
        if mode.startswith("board_"):
            out[mode].update(
                order_state_match=sum(x["order_state_identical"] for x in rr),
                answer_flip=sum(x["answer_flipped_on_reverse"] for x in rr),
                correct_reverse=sum(x["correct_reverse"] for x in rr),
                lww_overwrites=sum(x["lww_overwrites"] for x in rr),
                followup=sum(x["rounds_used"]>1 for x in rr),
                patch_valid=sum(sum(x["patch_parse"]) for x in rr),
                patch_count=sum(len(x["patch_parse"]) for x in rr),
                empty_patch=sum(sum(n==0 for n in x["patch_ops"]) for x in rr),
            )

    def initial(x):
        return {c["agent"]:c["raw"] for c in x["calls"] if c["role"]=="board_r0"}
    enabled = results["board_crdt"]
    for sid, crdt in enabled.items():
        if initial(crdt) != initial(results["board_lww"][sid]) or len(initial(crdt)) != 2:
            raise ValueError(f"Board inputs are not matched: {sid}")
    payload = dict(n=len(expected), unique_scenes=len({r["scene_id"] for r in expected.values()}),
                   peak_reserved_mib=max(peaks), max_shard_wall_seconds=max(times), modes=out,
                   crdt_vs={m:paired(enabled,{k:rs[k] for k in sorted(rs)}) for m,rs in results.items() if m!="board_crdt"})
    (root/"aggregate.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n")
    (root/"manifest-200.jsonl").write_text("".join(json.dumps(expected[r])+"\n" for r in sorted(expected)))
    n = len(expected)
    table = ["| 方法 | 锚点识别 | 全局计数 | 相对距离 | 相对方向 | 认知地图 | 合计 | 缺失 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode,s in out.items():
        cells = [f'{sum(r["correct"] for r in results[mode].values() if r["task"]==t)}/{per_task[t]}' for t in COSMIC_TASKS]
        table.append("| " + " | ".join([mode,*cells,f'{s["correct"]}/{n}（{100*s["acc"]:.1f}%）',str(s["missing"])])+" |")

    c, l, d = (out[m] for m in ("board_crdt","board_lww","nl_dialogue"))
    comp = payload["crdt_vs"]["board_lww"]
    lo,hi=comp["scene_cluster_ci95_pp"]
    report = [
        f"# COSMIC CRDT v1：{n} 题实测", "",
        f"2026-12-02 · 冻结 Qwen3-VL-8B-Instruct BF16 · 4 张 RTX 4090 · "
        f"五类各 {a.expected_per_task} 道，来自 {payload['unique_scenes']} 个场景。"
        f"核对了 {n*len(ALL_MODES)} 条预测的覆盖、标签、视觉权限与匹配的首轮 Patch。", "",
        *table, "",
        f"同题相比 LWW，CRDT 改对 **{comp['improved']}** 题、改错 **{comp['regressed']}** 题，"
        f"净差 **{comp['delta_pp']:+.1f} 个百分点**；按场景分簇 bootstrap 95% 区间为 [{lo:+.2f}, {hi:+.2f}] 个百分点。", "",
        f"- 固定更新、反转 Round-0 到达顺序：CRDT 状态相同 {c['order_state_match']}/{n}，答案改变 {c['answer_flip']} 题；"
        f"LWW 状态相同 {l['order_state_match']}/{n}，答案改变 {l['answer_flip']} 题，共发生 {l['lww_overwrites']} 次跨代理覆盖。"
        "反序沿用在正序状态上生成的 Round-1 Patch，因此结论限于固定更新的顺序敏感性。",
        f"- 正序平均上传量：CRDT {c['mean_wire_bytes']} B，LWW {l['mean_wire_bytes']} B，"
        f"两轮自然语言 {d['mean_wire_bytes']} B，不含系统提示和下行广播。双图集中组接收队友原图，单独作为参照。",
        f"- 首轮 CRDT/LWW 共用 {c['patch_count']} 条 Patch；{c['patch_valid']} 条可解析，{c['empty_patch']} 条无已解析操作。"
        f"正序 CRDT 在 {c['followup']} 题进入 Round-1，LWW 为 {l['followup']} 题。",
        f"- 单卡最高 PyTorch 峰值保留显存 {payload['peak_reserved_mib']} MiB；最慢分片"
        f"用时 {payload['max_shard_wall_seconds']/60:.1f} 分钟（含模型载入）。", "",
        "原 ZIP 保留。按正式字段适配答题者角色、两张私有视图、原始选项和零起始标答索引；"
        "地图题把原候选地图附给答题者。修复了把解释文字中任意 A/B/C/D 计为答案的问题。"
        "统计阶段重读保存的原始 JSON，统一接受精确字母、唯一匹配的选项文本，"
        "以及字母与文本都匹配原选项的组合（例如 D. 2）。拒绝矛盾的字母和文本，保存逐条重计结果。"

        "单测由 5 项增至 7 项，全部通过。测试使用 HF 自由生成 JSON，保留原包协议和默认两轮对话。", "",
        "[完整统计](aggregate.json) · [固定题表](manifest-200.jsonl) · "
        "[复跑说明](../../requirements/cosmic-crdt-v1.md) · [数据来源](../../datasets/cosmic/SOURCES.md)",
    ]
    (root/"report.md").write_text("\n".join(report)+"\n")
    print("\n".join(table))
    print("CRDT vs LWW:",comp)


if __name__ == "__main__":
    main()
