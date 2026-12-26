"""Checked shard merge and paired, group-resampled analysis for GT-only repair."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..d5_replay.protocol import fingerprint, save
from ..d5_replay.report import paired_effects
from .design import PROTOCOL, arms

CHECKS = (
    ("guard", "tail"), ("path", "tail"), ("guard", "mass"), ("guard", "mean_guard"),
    ("guard", "quarter"), ("guard", "phase_guard"), ("phase_guard", "tail"),
    ("guard", "hard_tail"), ("masked_tail", "tail"), ("guard", "masked_tail"),
    ("mass", "sham"), ("shape", "sham"), ("mass", "tail"), ("guard", "gentle"),
    ("tail", "decode"), ("tail", "sham_decode"), ("tail", "sham"), ("restore", "sham"),
    ("restore", "tail"), ("gentle", "tail"), ("qk_tail", "tail"), ("qk_tail", "eligible_fixed"),
    ("qk_restore", "restore"), ("qk_restore", "qk_tail"), ("qk_decode", "decode"),
    ("qk_tail", "qk_sham_decode"), ("qk_restore", "sham"),
    ("early", "tail"), ("split", "tail"), ("uniform", "tail"), ("full", "tail"),
    ("path", "full"), ("path", "uniform"), ("path", "split"), ("path", "early"),
    ("path", "read"), ("path", "write"), ("path", "path_sham"),
    ("sham", "vanilla"), ("sham_decode", "decode"), ("path_sham", "vanilla"),
    ("tail", "native_tail"), ("delete_gt", "vanilla"), ("tail", "delete_gt"),
    ("guard", "delete_gt"), ("path", "delete_gt"),
)


def load_rows(root):
    files = sorted(root.glob("shard-*/manifest.json"))
    if not files:
        raise ValueError("missing GT manifests")
    master = json.loads(files[0].read_text(encoding="utf8"))
    protocol = master["protocol"]
    n = master["shards"]
    if (protocol["version"] != PROTOCOL or len(files) != n or n != protocol["config"]["shards"]):
        raise ValueError("incompatible protocol or missing shards")
    suite = arms(protocol["config"]["suite"])
    if [a.name for a in suite] != protocol["arms"]:
        raise ValueError("different arm definitions")
    rows = []
    for rank, file in enumerate(files):
        m = json.loads(file.read_text(encoding="utf8"))
        if (rank != m["rank"] or n != m["shards"] or m["signature"] != master["signature"]
                or fingerprint(m["protocol"]) != m["signature"]):
            raise ValueError(f"incompatible manifest at {file}")
        selection = protocol["selection"][rank::n]
        expected = {f"row-{i:06d}.json" for i, _, _ in selection}
        if {p.name for p in file.parent.glob("row-*.json")} != expected:
            raise ValueError(f"missing or unexpected row files at {file.parent}")
        for i, sid, family in selection:
            path = file.parent / f"row-{i:06d}.json"
            row = json.loads(path.read_text(encoding="utf8"))
            checksum = row.pop("checksum")
            if checksum != fingerprint(row) or (row["signature"], row["index"], row["id"], row["family"]) != (
                    m["signature"], i, sid, family):
                raise ValueError(f"invalid row {path}")
            if set(row["arms"]) != set(protocol["arms"]) or row["gt_end"]+row["suffix"]+1 != row["prompt_tokens"]:
                raise ValueError(f"missing arms or invalid boundaries at {path}")
            for a in suite:
                result = row["arms"][a.name]
                k = min(row["suffix"], protocol["config"]["budget"])
                count = {"none": 0, "full": row["suffix"]}.get(a.schedule, k)
                if (result["replay_tokens"] != count or
                        not isinstance(result["eval"]["behavior_correct"], bool)):
                    raise ValueError(f"wrong budget or invalid score: {a.name} in {path}")
                if "reused" in result:
                    original = row["arms"][result["reused"]]
                    if {k: v for k, v in result.items() if k != "reused"} != original:
                        raise ValueError(f"invalid generation reuse: {path}")
            rows.append(row)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate sample IDs")
    return master, sorted(rows, key=lambda r: r["index"])


def fraction(a, b):
    return round(float(a) / b, 6) if b else None


def summarize_group(rows, names):
    if not rows:
        return None
    n = len(rows)
    families = [r["family"] for r in rows]
    y = {name: np.array([r["arms"][name]["eval"]["behavior_correct"] for r in rows], dtype=int)
         for name in names}
    base = y["vanilla"]
    induced = (y["delete_gt"] == 1) & (base == 0)
    improvements = {}
    for name in names:
        score = y[name]
        items = [r["arms"][name] for r in rows]
        gains, losses = score > base, score < base
        computed = [x for x in items if not x.get("reused")]
        leakage = {}
        for field in ("dpr", "drr"):
            hits = [x["eval"][field+"_hit"] for x in items if x["eval"][field+"_applicable"]]
            leakage[field] = dict(hits=sum(hits), n=len(hits), rate=fraction(sum(hits), len(hits)))
        improvements[name] = dict(correct=int(score.sum()), accuracy=fraction(score.sum(), n),
            wins=int(gains.sum()), losses=int(losses.sum()), loss_rate=fraction(losses.sum(), int(base.sum())),
            induced_rescues=int(score[induced].sum()), induced_recovery=fraction(score[induced].sum(), int(induced.sum())),
            both_wrong_rescues=int(score[(base == 0) & (y["delete_gt"] == 0)].sum()),
            missed_eos=sum(not x["stopped"] for x in items), empty=sum(x["eval"]["empty"] for x in items),
            leakage=leakage,
            categories=dict(Counter(x["eval"]["category"] for x in items)),
            loss_types=dict(Counter(x["eval"]["category"] for x, lost in zip(items, losses) if lost)),
            rescue_types=dict(Counter(r["arms"]["vanilla"]["eval"]["category"]
                                      for r, won in zip(rows, gains) if won)),
            mean_replay_tokens=float(np.mean([x["replay_tokens"] for x in items])),
            timed_n=len(computed),
            prep_ms=float(np.mean([x["prep_ms"] for x in computed])) if computed else None,
            decode_ms=float(np.mean([x["decode_ms"] for x in computed])) if computed else None)
    pairs = [(a, b) for a, b in CHECKS if a in y and b in y]
    effects = {a+" - "+b: y[a]-y[b] for a, b in pairs}
    effects.update({a+" - vanilla": y[a]-base for a in names if a != "vanilla"})
    for key, a, b, c, d in (
            ("phase x mass", "tail", "shape", "mass", "sham"),
            ("fixed interaction", "tail", "sham_decode", "restore", "sham"),
            ("qk interaction", "qk_tail", "qk_sham_decode", "qk_restore", "sham")):
        if all(k in y for k in (a, b, c, d)):
            effects[key] = y[a]-y[b]-y[c]+y[d]
    contrasts = paired_effects(families, effects)
    for a, b in pairs:
        delta = y[a]-y[b]
        contrasts[a+" - "+b].update(wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
            changed_tokens=sum(r["arms"][a]["token_hash"] != r["arms"][b]["token_hash"] for r in rows))
    return dict(n=n, families=len(set(families)), induced=int(induced.sum()),
                vanilla_correct=int(base.sum()), arms=improvements, contrasts=contrasts)


def summarize(rows, names, budget):
    all_rows = summarize_group(rows, names)
    groups = {"long": [r for r in rows if r["suffix"] > budget],
              "short": [r for r in rows if r["suffix"] <= budget],
              "multi": [r for r in rows if r["gt_messages"] > 2],
              "single": [r for r in rows if r["gt_messages"] == 2]}
    for f in ("position", "poll_type"):
        for k in sorted({r[f] for r in rows}):
            groups[f+"="+k] = [r for r in rows if r[f] == k]
    strata = {k: summarize_group(group, names) for k, group in groups.items()}
    probes = [r["probe"]["qk"] for r in rows]
    probes_long = [r for r in groups["long"] if "write" in r["probe"]]
    overlap = []
    for r in probes_long:
        tail = set(range(r["prompt_tokens"]-1-budget, r["prompt_tokens"]-1))
        path = set(r["probe"]["positions"].get("path", tail))
        overlap.append(len(path & tail))
    diag = dict(head_queries=sum(p["heads"] for p in probes),
                boosted_head_queries=sum(p["boosted_heads"] for p in probes),
                mean_positive_mass=float(np.mean([p["boost_mass"] for p in probes])),
                mean_negative_mass=float(np.mean([p["reduction_mass"] for p in probes])),
                qk_age_counts=dict(Counter(str(p["age"]) for p in probes)),
                path_rows=len(probes_long), path_differs=sum(x < budget for x in overlap),
                mean_path_tail_overlap=float(np.mean(overlap)) if overlap else None)
    diag["guard"] = {}
    for stage in ("replay", "last_prompt", "continuation"):
        observed = [r["probe"]["guard"][stage] for r in rows if stage in r["probe"]["guard"]]
        if observed:
            count = sum(v["head_queries"] for v in observed)
            diag["guard"][stage] = dict(n_rows=len(observed), head_queries=count,
                positive=sum(v["positive"] for v in observed),
                mean_positive_log_odds=sum(v["positive_log_odds"] for v in observed)/count,
                mean_negative_log_odds=sum(v["negative_log_odds"] for v in observed)/count)
    return dict(overall=all_rows, strata=strata, diagnostics=diag)


def report(root):
    m, rows = load_rows(root)
    p = m["protocol"]
    names, budget = p["arms"], p["config"]["budget"]
    out = summarize(rows, names, budget)
    out.update(signature=m["signature"], config=p["config"], git=m["git"])
    save(root / "summary.json", out)
    total, long = out["overall"], out["strata"]["long"]
    lines = ["# 已知污染位置的修复实验", "",
        f"模型 `{p['model']}`，配置 `{p['config']['suite']}`，预算 {budget}。"
        f"共 {total['n']} 条，{total['families']} 个基础任务。"
        f"直接删除 GT 后正确、污染输入错误共 {total['induced']} 条。",
        "完整贪心生成，按官方行为指标评分。误伤指污染输入本来答对，干预后答错。"
        "删除参照由污染输入删去 GT 消息后重新编码生成。没有测定位器或干净误报。", "",
        "## 优先比较", ""]
    for key, group, label in (("guard - tail", total, "所有历史"),
                              ("path - tail", long, "后缀超预算")):
        if key.split(" ")[0] not in names:
            continue
        if not group:
            lines.append(f"- {key} 在{label}组没有可比较样本。")
        else:
            c = group["contrasts"][key]
            lines.append(f"- {key}（{label}，{group['n']} 条，{group['families']} 组）"
                         f"为 {c['delta_pp']:+.2f} 个百分点，95% 区间 {c['ci95_pp']}，"
                         f"挽救 {c['wins']}，误伤 {c['losses']}。")
    if lines[-1] == "":
        lines.append("本配置复核上轮的 GT 对照。")
    lines += ["", "## 完整生成", "",
              "|方法|答对|相比 vanilla 挽救 / 误伤|其中诱错挽救|未遇 EOS / 空输出|DPR|DRR|平均重算位置数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, a in total["arms"].items():
        rates = ["{hits}/{n}".format(**v) if v["n"] else "—" for v in a["leakage"].values()]
        lines.append(f"|{name}|{a['correct']}|{a['wins']} / {a['losses']}|{a['induced_rescues']}|"
                     f"{a['missed_eos']} / {a['empty']}|{rates[0]}|{rates[1]}|{a['mean_replay_tokens']:.1f}|")
    lines += ["", "删除参照另做完整预填。表中重算位置只统计原缓存上重新计算的后缀。"
              "DPR 和 DRR 是官方污染诊断的命中数 / 适用样本数，分母可能随方法变化。", "",
              "## 配对比较", "",
              "差值单位为百分点。按基础任务配对重采样 5,000 次，行等权，95% 区间未经多重比较校正。"
              "仅一个基础任务时不报区间。分层只作描述。", "",
              "|左减右|所有历史|后缀超预算|所有历史中生成 token 序列变化数|", "|---|---:|---:|---:|"]
    for key, d in total["contrasts"].items():
        def fmt(group):
            if not group:
                return "—"
            c = group["contrasts"][key]
            return f"{c['delta_pp']:+.2f} {c['ci95_pp']}"
        lines.append(f"|{key}|{fmt(total)}|{fmt(long)}|{d.get('changed_tokens', '—')}|")
    audit = out["diagnostics"]
    lines += ["", "## 局部诊断", "",
              f"固定原始提示末查询，对 GT 做固定旋转后，{audit['boosted_head_queries']} / "
              f"{audit['head_queries']} 个层与头的组合增加了 GT 注意力。"
              f"平均正向质量变化 {audit['mean_positive_mass']:.6f}，"
              f"平均负向变化绝对值 {audit['mean_negative_mass']:.6f}。"
              "这些读数不能视作独立样本，也不能直接解释完整生成的变化。",
              f"超预算且计算过位置分数的 {audit['path_rows']} 条中，"
              f"{audit['path_differs']} 条的 path 与 tail 重算位置不同。",
              "其他分层、误差类型、任务等权估计和计时见 [summary.json](summary.json)。"
              "若 sham 或 path_sham 已引起明显漂移，应先核查数值实现。"]
    if audit["guard"]:
        lines += ["", "在 guard 自己的生成轨迹上，固定各头当前的查询，统计原始 D5 若用于 GT 会使读取增加的次数。"
                  "每个位置、层和头计一次，长序列权重更大。", "",
                  "|阶段|有记录的输入|增加次数 / 总次数|平均截去的正对数赔率变化|",
                  "|---|---:|---:|---:|"]
        for stage, v in audit["guard"].items():
            lines.append(f"|{stage}|{v['n_rows']}|{v['positive']} / {v['head_queries']}|"
                         f"{v['mean_positive_log_odds']:.6f}|")
    (root / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print(f"Verified {len(rows)} GT rows -> {root / 'REPORT.md'}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
