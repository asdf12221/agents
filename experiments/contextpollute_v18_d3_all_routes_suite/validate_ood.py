"""Fail closed on missing/duplicated views. Retain raw results on the server."""
import json
import sys
from pathlib import Path
from collections import Counter
from v17_common import print_dual_view_summary, paired_bootstrap

ARMS = {
    "r1": [
        "vanilla",
        "r1_flip_only",
        "r1_flip_and_verify",
        "r1_flip_replay"
    ],
    "r2": [
        "vanilla",
        "r2_attn_only",
        "r2_attn_minus_entity",
        "r2_attn_entity_conflict"
    ],
    "r3": [
        "vanilla",
        "r3_voi_gate_d5",
        "r3_voi_gate_replay"
    ],
    "r4_r6_r10": [
        "vanilla",
        "r4_zero_hist",
        "r6_dual_track",
        "r10_fragility"
    ],
    "r5_r7_r9": [
        "vanilla",
        "r5_phase_grad",
        "r7_logit_lens",
        "r9_surprisal_gap"
    ],
    "r8_r12_r13": [
        "vanilla",
        "r8_schema_guard",
        "r12_default_age_recall",
        "r13_schema_align"
    ],
    "r11": [
        "vanilla",
        "r11_circuit_full_d5",
        "r11_circuit_head_d5"
    ]
}

def rows(p):
    with Path(p).open(encoding="utf8") as f:
        return [json.loads(x) for x in f if x.strip()]

def validate(path, stage, shards, limit, labels):
    src = Path("third_party/Contextpollute/data")
    val, test = [rows(src/name) for name in ("val.jsonl", "test_ood_600.jsonl")]
    seeds = lambda data: {x["provenance"]["seed_id"] for x in data}
    if len(val)!=1121 or len(test)!=600 or seeds(val)&seeds(test) or len(seeds(test))!=328:
        raise ValueError("Unexpected dataset or overlapping seeds")
    if stage == "label":
        import torch
        blocks = [torch.load(path/f"shards/label.{i}.pt", map_location="cpu", weights_only=True) for i in range(shards)]
        ds = {k: torch.cat([b[k] for b in blocks]) for k in ("labels","weights","h_cur","h_unit","scalars")}
        meta = ds["meta_rows"] = sum([b["meta_rows"] for b in blocks], [])
        keys = {(r["id"], r["view"], r["unit"]) for r in meta}
        if len(keys)!=len(meta) or any(val[r["idx"]]["id"]!=r["id"] or r["idx"] >= (labels or len(val)) for r in meta):
            raise ValueError("Wrong training split or duplicate labels")
        if any(len(x)!=len(meta) or not x.isfinite().all() for k,x in ds.items() if k!="meta_rows"):
            raise ValueError("Invalid training tensors")
        stats = Counter(r["outcome"] for r in meta)
        print("Training labels",stats,"eligible rows",len({r["id"] for r in meta}))
        (path/"label_audit.json").write_text(json.dumps(meta))
        if not stats["fix"]: raise ValueError("No positive examples for gate fitting")
        torch.save(ds,path/"voi_val_dataset.pt")
        return
    data = test[:limit or len(test)]
    ref = {x["sample_id"]: x["arms"] for x in rows("results/contextpollute_v11_clean_causal_qwen8b/ood600.jsonl")}
    expected = {(r["id"],v):r["provenance"]["seed_id"] for r in data for v in ("polluted","clean")}
    records = []
    for i in range(shards):
        block = rows(path/f"shards/ood600.shard{i}.jsonl")
        if {r["sample_id"] for r in block}!={r["id"] for r in data[i::shards]}: raise ValueError(f"shard {i} coverage")
        records.extend(block)
    got = {(r["sample_id"],r["view"]): r["seed_id"] for r in records}
    if len(records)!=len(expected) or expected!=got: raise ValueError("Missing/duplicate ID, view or seed mismatch")
    order = {key:i for i,key in enumerate(expected)}
    records.sort(key=lambda r:order[r["sample_id"],r["view"]])
    arms = list(records[0]["arms"])
    if set(arms)!=set(ARMS[stage]) or any(set(r["arms"])!=set(arms) for r in records):
        raise ValueError("Inconsistent arms")
    mismatch = []
    for r in records:
        name = "original_vanilla" if r["view"]=="clean" else "polluted_vanilla"
        old = ref[r["sample_id"]][name]["eval"]
        if any(bool(old[k])!=r["arms"]["vanilla"][k] for k in ("decision_correct","behavior_correct","tool_name_correct","arg_exact_match")):
            mismatch.append([r["sample_id"],r["view"]])
    print("Vanilla discrepancies vs v11:",len(mismatch))
    (path/"baseline_diff.json").write_text(json.dumps(mismatch))
    if len(mismatch) > len(records)*.02: raise ValueError("Vanilla drift exceeds 2%, review before continuing")
    text = print_dual_view_summary(records, arms, stage)
    (path/"ood600.summary.txt").write_text(text+"\n")
    summary=[]
    for v in ("polluted","clean"):
        sub=[r for r in records if r["view"]==v]
        hits=lambda a:[int(r["arms"][a]["behavior_correct"]) for r in sub]
        a=hits("vanilla")
        d5_name = "original_d3_d5_neg4096" if v=="clean" else "d3_d5_neg4096"
        d5 = [int(ref[r["sample_id"]][d5_name]["eval"]["behavior_correct"]) for r in sub]
        for arm in arms + ["v11_d3_d5_neg4096"]:
            b=d5 if arm=="v11_d3_d5_neg4096" else hits(arm)
            vs_d5=paired_bootstrap(d5,b,[r["seed_id"] for r in sub])
            delta=paired_bootstrap(a,b,[r["seed_id"] for r in sub])
            summary.append(dict(view=v,arm=arm,n=len(a),correct=sum(b),win=sum(x<y for x,y in zip(a,b)),
                                loss=sum(x>y for x,y in zip(a,b)),vs_d5_ci_pp=[round(x*100,4) for x in vs_d5],delta_ci_pp=[round(x*100,4) for x in delta]))
    (path/"paired.json").write_text(json.dumps(summary,indent=2))
    tmp=path/"merged.tmp"
    tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf8")
    tmp.replace(path/"ood600.jsonl")

if __name__=="__main__":
    validate(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
