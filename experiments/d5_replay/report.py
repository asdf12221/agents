"""Merge complete shards and summarize paired behavior by source trajectory."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .cache import ARMS
from .protocol import fingerprint, save


NAMES = tuple(a.name for a in ARMS)
CONTRASTS = (
    ("sham", "vanilla"), ("fixed_sham_decode", "fixed_decode"),
    ("fixed_restore", "sham"), ("fixed_sham_decode", "sham"), ("fixed_both", "fixed_sham_decode"),
    ("fixed_both", "fixed_decode"), ("fixed_restore", "fixed_both"),
    ("qk_decode", "fixed_decode"), ("qk_restore", "sham"), ("qk_sham_decode", "sham"),
    ("qk_sham_decode", "qk_decode"), ("qk_both", "qk_decode"),
    ("qk_both", "qk_sham_decode"), ("qk_restore", "fixed_restore"),
    ("qk_both", "fixed_both"), ("qk_both", "eligible_fixed"),
    ("qk_restore", "qk_both"),
)


def load_rows(root):
    manifests = sorted(root.glob("shard-*/manifest.json"))
    if not manifests:
        raise ValueError("missing manifests")
    master = json.loads(manifests[0].read_text(encoding="utf8"))
    n = master["shards"]
    if len(manifests) != n:
        raise ValueError(f"expected {n} shards")
    rows = []
    for rank, file in enumerate(manifests):
        m = json.loads(file.read_text(encoding="utf8"))
        if (rank != m["rank"] or n != m["shards"] or m["signature"] != master["signature"]
                or fingerprint(m["protocol"]) != m["signature"]):
            raise ValueError(f"incompatible manifest: {file}")
        for i, sid, family in m["protocol"]["selection"][rank::n]:
            path = file.parent / f"row-{i:06d}.json"
            if not path.is_file():
                raise ValueError(f"incomplete shard: {path}")
            r = json.loads(path.read_text(encoding="utf8"))
            if (r["signature"], r["index"], r["id"], r["family"]) != (m["signature"], i, sid, family):
                raise ValueError(f"row does not match manifest: {path}")
            for view in ("polluted", "clean"):
                obs = r["views"][view]
                if set(obs["arms"]) != set(NAMES):
                    raise ValueError(f"incomplete arms: {path}")
                for a in obs["arms"].values():
                    if len(a["attention"]) != len(obs["spans"]):
                        raise ValueError(f"missing measured attention: {path}")
            rows.append(r)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate evaluation rows")
    return master, sorted(rows, key=lambda r: r["index"])


def fraction(n, d):
    return round(n / d, 6) if d else None


def paired_effects(families, effects, draws=5000):
    """Row-weighted paired differences. Resample whole groups and retain group multiplicities."""
    _, inv = np.unique(families, return_inverse=True)
    size = np.bincount(inv)
    g = len(size)
    sums = np.stack([np.bincount(inv, weights=v) for v in effects.values()], axis=1)
    rng = np.random.default_rng(17043)
    weights = rng.multinomial(g, np.ones(g) / g, size=draws)
    boot = 100 * (weights @ sums) / (weights @ size)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {name: dict(delta_pp=round(100 * float(np.mean(d)), 4),
                       group_equal_pp=round(100 * float(np.mean(sums[:, i] / size)), 4),
                       ci95_pp=[round(float(lo[i]), 4), round(float(hi[i]), 4)] if g > 1 else None)
            for i, (name, d) in enumerate(effects.items())}


def outcomes(rows, view):
    return {a: np.array([r["views"][view]["arms"][a]["eval"]["behavior_correct"]
                         for r in rows], dtype=int) for a in NAMES}


def summarize_view(rows, view, tau):
    states = [r["views"][view] for r in rows]
    y = outcomes(rows, view)
    base = y["vanilla"]
    effects = {a+" - "+b: y[a]-y[b] for a, b in CONTRASTS}
    for policy in ("fixed", "qk"):
        effects[policy + " interaction"] = (y[policy + "_both"] - y[policy + "_sham_decode"]
                                           - y[policy + "_restore"] + y["sham"])
    effects.update({a+" - vanilla": y[a]-base for a in NAMES[1:]})
    contrasts = paired_effects([r["family"] for r in rows], effects)
    for a, b in CONTRASTS:
        delta = y[a] - y[b]
        contrasts[a+" - "+b].update(wins=int((delta == 1).sum()), losses=int((delta == -1).sum()),
            changed_tokens=int(sum(s["arms"][a]["token_hash"] != s["arms"][b]["token_hash"] for s in states)))
    methods = {}
    for a in NAMES:
        outputs = [r["arms"][a] for r in states]
        delta = y[a] - base
        methods[a] = dict(correct=int(y[a].sum()), wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                          accuracy=fraction(int(y[a].sum()), len(rows)),
                          missed_eos=sum(not v["stopped"] for v in outputs),
                          empty=sum(v["eval"]["empty"] for v in outputs),
                          non_call_on_call=sum(r["decision"] == "CALL_TOOL" and
                                               v["eval"]["predicted_action"] != "CALL_TOOL"
                                               for v, r in zip(outputs, rows)),
                          categories=dict(Counter(v["eval"]["category"] for v in outputs)),
                          lost_by_error=dict(Counter(v["eval"]["category"] for v, d in zip(outputs, delta) if d < 0)),
                          rescued_by_error=dict(Counter(s["arms"]["vanilla"]["eval"]["category"]
                                                       for s, d in zip(states, delta) if d > 0)),
                          mean_replayed_tokens=float(np.mean([v["replay_tokens"] for v in outputs])))
    events = [(event, s["arms"], i) for s in states for i, event in enumerate(s["spans"])]
    chosen = [(e, a, i) for e, a, i in events if e["age"] > 0]
    audit = dict(active_rows=sum(bool(s["spans"]) for s in states),
                 replayable_rows=sum(s["arms"]["sham"]["replay_tokens"] > 0 for s in states),
                 applied_qk_rows=sum(any(e["age"] for e in s["spans"]) for s in states),
                 selected_events=len(events), nonzero_age_events=len(chosen),
                 status=dict(Counter(e["status"] for e, _, _ in events)),
                 age_histogram=dict(Counter(str(e["age"]) for e, _, _ in events)),
                 mean_search_ms=float(np.mean([s["search_ms"] for s in states])),
                 predicted_joint_hits=sum(e["met_joint"] for e, _, _ in chosen),
                 live_hits={a: sum(arms[a]["attention"][i] <= tau * arms["vanilla"]["attention"][i]
                                   for _, arms, i in chosen)
                            for a in ("qk_decode", "qk_both", "qk_restore", "eligible_fixed")})
    if chosen:
        audit["mean_abs_prediction_error"] = {
            a: float(np.mean([abs(e["predicted_joint"] - arms[a]["attention"][i])
                              for e, arms, i in chosen])) for a in ("qk_decode", "qk_both")}
    return dict(arms=methods, contrasts=contrasts, diagnostics=audit)


def summarize(rows, tau):
    out = dict(n=len(rows), families=len({r["family"] for r in rows}), tau=tau)
    for v in ("polluted", "clean"):
        out[v] = summarize_view(rows, v, tau)
    polluted, clean = outcomes(rows, "polluted"), outcomes(rows, "clean")
    induced = (clean["vanilla"] == 1) & (polluted["vanilla"] == 0)
    out["induced"] = dict(n=int(induced.sum()), rescued={a: int(polluted[a][induced].sum()) for a in NAMES})
    # Descriptive only, do not treat post-hoc strata as separate replications.
    for field in ("position", "poll_type"):
        out[field] = {}
        for level in sorted({r[field] for r in rows}):
            group = [r for r in rows if r[field] == level]
            y = outcomes(group, "polluted")
            out[field][level] = dict(n=len(group), families=len({r["family"] for r in group}),
                                     correct={k: int(v.sum()) for k, v in y.items()},
                                     paired={a+" - "+b: {"wins": int((y[a] > y[b]).sum()),
                                                         "losses": int((y[a] < y[b]).sum())}
                                             for a, b in CONTRASTS})
    return out


def report(root):
    m, rows = load_rows(root)
    out = summarize(rows, float(m["protocol"]["config"]["tau"]))
    out.update(signature=m["signature"], model=m["protocol"]["model"], git=m["protocol"]["git"])
    save(root / "summary.json", out)
    lines = ["# D5 配对探索", "",
             f"模型 `{out['model']}`，提交 `{out['git']}`。每个视图 {out['n']} 条，来自 {out['families']} 个基础任务。",
             "行为计分使用完整贪心输出。挽救与误伤均相对同视图 vanilla。分组是描述性的。", "",
             f"原始干净正确且污染错误共 {out['induced']['n']} 条。", "",
             "|条件|污染答对|污染挽救 / 误伤|其中诱错挽救|干净答对|干净挽救 / 误伤|",
             "|---|---:|---:|---:|---:|---:|"]
    for name in NAMES:
        p, c = [out[v]["arms"][name] for v in ("polluted", "clean")]
        lines.append(f"|{name}|{p['correct']}|{p['wins']} / {p['losses']}|{out['induced']['rescued'][name]}"
                     f"|{c['correct']}|{c['wins']} / {c['losses']}|")
    lines += ["", "## 配对差与交互", "",
              "单位为百分点。95% 区间按基础任务重采样 5,000 次，未做多重比较校正。", "",
              "|对照|污染|干净|", "|---|---:|---:|"]
    for key in out["polluted"]["contrasts"]:
        cells = [out[v]["contrasts"][key] for v in ("polluted", "clean")]
        lines.append(f"|{key}|" + "|".join(f"{c['delta_pp']:+.2f} {c['ci95_pp']}" for c in cells) + "|")
    for v in ("polluted", "clean"):
        a = out[v]["diagnostics"]
        drift = out[v]["contrasts"]["sham - vanilla"]["changed_tokens"]
        lines += ["", f"### {v}", "",
                  f"原样重算导致 {drift}/{len(rows)} 条生成序列变化。"
                  f"可重算 {a['replayable_rows']} 条，QK 选择非零年龄 {a['applied_qk_rows']} 条。",
                  f"在 {a['nonzero_age_events']} 个非零年龄事件中，预测联合达标 {a['predicted_joint_hits']} 个，"
                  f"重算且维持老化后实际达标 {a['live_hits']['qk_both']} 个。"]
    lines += ["", "## 污染样本分层", "",
              "每格为左侧方法相对右侧方法的挽救 / 误伤条数。分层只用于事后检查。", "",
              "|分层|条数|基础任务|fixed_restore − sham|qk_both − fixed_both|qk_both − eligible_fixed|",
              "|---|---:|---:|---:|---:|---:|"]
    for field in ("position", "poll_type"):
        for level, group in out[field].items():
            cells = [group["paired"][k] for k in ("fixed_restore - sham", "qk_both - fixed_both",
                                                  "qk_both - eligible_fixed")]
            lines.append(f"|{level}|{group['n']}|{group['families']}|"
                         + "|".join(f"{c['wins']} / {c['losses']}" for c in cells) + "|")
    lines += ["", "各错误类型、未遇结束符、位置分层、实际注意力及年龄分布见 [汇总](summary.json)。"
              "重算和恢复构造的是缓存干预，不能单凭它证明自然中介或跨任务泛化。"]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"Verified {len(rows)} paired rows -> {root / 'REPORT.md'}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
