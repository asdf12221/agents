"""Reproduce the mainline audit with NumPy. Run from the repository root."""
import csv
import json
from pathlib import Path

import numpy as np

from replay_mainline import read, sha

ROOT = Path("results")
OUT = ROOT / "contextpollute_mainline_audit_20261212"
MODELS = ("qwen1.7b", "qwen4b", "qwen8b", "hermes3_8b", "llama31_8b")
BASE = "polluted_vanilla"
D5 = "d3_d5_rope4096"
OURS = "ours_" + D5


def check(test, why):
    if not test:
        raise ValueError(why)


def evaluate(rows, name):
    return np.array([r["arms"][name]["eval"]["behavior_correct"] for r in rows], dtype=int)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(a, b, seeds, strata):
    """Resample whole seeds with replacement. Recompute the macro mean in each draw."""
    _, g = np.unique(seeds, return_inverse=True)
    n = int(g.max()) + 1
    rng = np.random.default_rng(1221)
    draws = rng.integers(n, size=(10000, n))
    est, reps = [], []
    for val in sorted(set(strata)):
        mask = np.array(strata) == val
        counts = np.bincount(g[mask], minlength=n)
        sums = np.bincount(g[mask], weights=(b-a)[mask], minlength=n)
        den = counts[draws].sum(axis=1)
        check((den > 0).all(), "Missing stratum in bootstrap")
        reps.append(sums[draws].sum(axis=1) / den)
        est.append([a[mask].mean(), b[mask].mean()])
    x, y = np.mean(est, axis=0) * 100
    lo, hi = np.quantile(np.mean(reps, axis=0) * 100, [.025, .975])
    return [len(a), n, int(a.sum()), int(b.sum()), int((b > a).sum()), int((b < a).sum()),
            *(f"{z:.2f}" for z in (x,y,y-x,lo,hi))]


def main():
    replay = load(OUT / "replay.json")
    splits = replay["splits"]
    val = splits["val"]["rows"]
    ood = splits["test_ood_600"]["rows"]
    check(len(val) == 1121 and len(ood) == 600, "Split coverage")
    check({r[1] for r in val}.isdisjoint(r[1] for r in ood), "Seed overlap")
    check(all(x[2] == "CALL_TOOL" for x in ood), "OOD must be CALL only")
    for split in (val, ood):
        check(len({x[0] for x in split}) == len(split), "Duplicate split IDs")
    controls = load(ROOT / "contextpollute_v15_round1_alignment/alignment.json")
    for k,v in splits.items():
        check(v["sha256"] == controls["sha256"][k], k)
    for f,v in replay["groups"].items():
        check(not v["mismatches"] and v["sha256"] == sha(Path(f)), f)

    lines = []
    def compare(model, group, split, rows, ref, treatment):
        scores = paired(evaluate(rows, ref), evaluate(rows, treatment),
                        [r[1] for r in split], [r[2] for r in split])
        lines.append([model, group, ref, treatment] + scores)

    def validate(rows, split, path):
        sums = load(path.with_suffix(".summary.json"))
        check(sums["n"] == len(rows) == len(split), path)
        for arm in sums["arms"]:
            bits = evaluate(rows, arm)
            score = np.mean([bits[[r[2] == side for r in split]].mean() for side in {x[2] for x in split}])
            check(abs(sums["arms"][arm]["beh_mac"] - score * 100) <= .005001, (path, arm))

    for model in MODELS:
        for split, label in [(val, "val1121"), (ood, "ood600")]:
            f = ROOT / f"contextpollute_v9_d3_rope_{model}/{label}_v9.jsonl"
            rows = sorted(read(f), key=lambda r: r["orig_idx"])
            check([r["orig_idx"] for r in rows] == list(range(len(split))), f)
            validate(rows, split, f)
            compare(model, "v9_" + label, split, rows, BASE, D5)
            if model == "qwen4b" and split is val:
                val4 = rows
            if split is ood:
                compare(model, "v9_vs_d2", split, rows, "d3_d2_log_prior", D5)
        if model == "qwen1.7b":
            continue
        f = ROOT / f"contextpollute_v10_aligned_{model}/ood600_v10_aligned.jsonl"
        legacy = read(f)
        check(len(legacy) == 600, f)
        aligned = [None]*600
        for pos,r in enumerate(legacy):
            index = pos % 150 * 4 + pos // 150
            check(r["sample_id"] == str(pos % 150), "Unexpected v10 shard layout")
            ref = rows[index]
            check(all(r[k] == ref[k] for k in ("p_call", "n_d3_spans")), "D3 mismatch")
            for ka,kb in ((BASE,BASE),(OURS,D5)):
                check(all(r["arms"][ka][k] == ref["arms"][kb][k] for k in ("raw","eval")),
                      f"v10 alignment {model} {index}")
            aligned[index] = r
        validate(aligned, ood, f)
        for method in legacy[0]["arms"]:
            if method != OURS:
                compare(model, "v10_ood600", ood, aligned, method, OURS)
        if model == "qwen8b":
            ref8 = aligned
    with (OUT/"v10_index.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream,lineterminator="\n")
        w.writerow(["zero_based_line","shard","legacy_sample_id","orig_idx","id","seed_id"])
        for i in range(600):
            j = i % 150 * 4 + i // 150
            w.writerow([i,i//150,i%150,j,*ood[j][:2]])

    f = ROOT / "contextpollute_v11_clean_causal_qwen8b/ood600.jsonl"
    check(sha(f) == controls["sha256"]["v11_archive"], "v11 archive changed")
    v = {r["sample_id"]: r for r in read(f)}
    v11 = [v[r[0]] for r in ood]
    validate(v11, ood, f)
    check(sum(r["clean_n_triggered_spans"] > 0 for r in v11) == 576, "clean triggers")
    for ka,kb in ((BASE,BASE),("d3_d5_neg4096",OURS)):
        check(all(x["arms"][ka]["eval"] == y["arms"][kb]["eval"]
                  for x,y in zip(v11,ref8)), "v11 score mismatch")
    for arm in ("d3_d5_neg4096","d3_d5_pos4096","random_clean_d5_neg4096"):
        compare("qwen8b","v11_polluted",ood,v11,BASE,arm)
    compare("qwen8b","v11_clean",ood,v11,"original_vanilla","original_d3_d5_neg4096")

    fixed = ROOT/"contextpollute-kv-baseline-20261207"
    check(sha(fixed/"contextpollute_kv_baseline.py") == "81eb543dffd33bf5379211636e644e9289cf09af0e50e34d089b57f724e1d09c", "KV baseline changed")
    for file,model,split in (("ood600_qwen8b_decode_only_fixed","qwen8b",ood),
                             ("val_qwen4b_decode_only","qwen4b",val)):
        raw = read(fixed/(file+".jsonl"))
        lookup = {r["id"]:r for r in raw}
        check(len(lookup) == len(raw) == len(split), file)
        ordered = [lookup[x[0]] for x in split]
        for i,row in enumerate(ordered):
            row["arms"]["D3+D5"] = (v11[i]["arms"]["d3_d5_neg4096"] if split is ood
                                    else val4[i]["arms"][D5])
        compare(model,"fixed_vs_d5",split,ordered,BASE,"D3+D5")
        compare(model,"fixed_vs_mask",split,ordered,BASE,"polluted_kv_mask")
        if split is ood:
            for ka,kb in ((BASE,BASE),("original","original_vanilla")):
                check(np.array_equal(evaluate(ordered,ka), evaluate(v11,kb)), "fixed v11 mismatch")
            for op in sorted({r["rule_op"] for r in ordered}):
                keep = [i for i,r in enumerate(ordered) if r["rule_op"] == op]
                compare(model,op,[ood[i] for i in keep],[ordered[i] for i in keep],BASE,"D3+D5")

    ids = None
    for model in MODELS[1:]:
        f = ROOT/f"contextpollute_v10_bfcl_hard_{model}/bfcl_v10.jsonl"
        rows = read(f)
        uid = [(r["subset"],r["id"]) for r in rows]
        check(len(set(uid)) == len(rows), "duplicate BFCL IDs")
        if model == "hermes3_8b" and len(rows) == 83:
            continue
        check(len(rows) == 400 and (ids is None or set(uid) == ids), "BFCL support")
        ids = set(uid)
        def tool_hits(k):
            hits = []
            for r in rows:
                a = r["arms"][k]
                names = a["pred_names"]
                ok = bool(names and names[0] in r["gold_names"])
                check(ok == a["correct"], "BFCL tool scoring")
                hits.append(int(ok))
            return np.array(hits)
        lines.append([model,"v10_bfcl_tool_only",BASE,OURS]+
                     paired(tool_hits(BASE),tool_hits(OURS),list(range(len(rows))),["tool"]*len(rows)))

    with (OUT/"paired.csv").open("w",newline="",encoding="utf-8") as stream:
        w = csv.writer(stream,lineterminator="\n")
        w.writerow("model group baseline method n clusters base_hits hits wins losses base_pct pct delta_pp lo95_pp hi95_pp".split())
        w.writerows(lines)
    print(len(lines), "paired comparisons verified")


if __name__ == "__main__":
    main()
