import json
from collections import Counter
from pathlib import Path

data_path = Path("third_party/Contextpollute/data/test_ood_600.jsonl")
v10_path = Path("results/contextpollute_v10_aligned_qwen4b/ood600_v10_aligned.jsonl")

data_list = [json.loads(l) for l in data_path.open() if l.strip()]
v10_rows = [json.loads(l) for l in v10_path.open() if l.strip()]

print("data_list[0] keys:", list(data_list[0].keys()))
print("data_list[0] meta:", {k: data_list[0][k] for k in data_list[0] if k not in ("original_context", "polluted_context", "current_tools", "oracle_state_view")})

def get_beh(r, arm):
    return int(bool(r["arms"][arm]["eval"]["behavior_correct"]))

def get_ptype(idx):
    dr = data_list[idx]
    for k in ("pollution_type", "type", "category", "contamination_type"):
        if dr.get(k):
            return str(dr[k])
    prov = dr.get("provenance") or {}
    if isinstance(prov, dict):
        for k in ("pollution_type", "type", "category"):
            if prov.get(k):
                return str(prov[k])
    return str(dr.get("id", "unknown"))

stats = {}
d5_gt_ds = Counter()
ds_gt_d5 = Counter()
d5_loss = Counter()
d5_fail_nspans = Counter()

for r in v10_rows:
    sid = int(r["sample_id"])
    pt = get_ptype(sid)
    van = get_beh(r, "polluted_vanilla")
    ds = get_beh(r, "delete_and_shift_kveraser")
    lsr = get_beh(r, "local_suffix_repair_erase")
    d5 = get_beh(r, "ours_d3_d5_rope4096")
    d2 = get_beh(r, "ours_d3_d2_log_prior")

    st = stats.setdefault(pt, Counter())
    st["n"] += 1
    st["van"] += van
    st["ds"] += ds
    st["lsr"] += lsr
    st["d5"] += d5
    st["d2"] += d2
    st["wins_d5_van"] += int(d5 == 1 and van == 0)
    st["loss_d5_van"] += int(d5 == 0 and van == 1)

    if d5 == 1 and ds == 0:
        d5_gt_ds[pt] += 1
    if ds == 1 and d5 == 0:
        ds_gt_d5[pt] += 1
    if van == 1 and d5 == 0:
        d5_loss[pt] += 1
    if d5 == 0:
        d5_fail_nspans[(pt, r.get("n_d3_spans", 0))] += 1

print("\n=== V10 ALIGNED QWEN3-4B BY POLLUTION TYPE (N=600) ===")
print(f"{'Type':15s} | {'N':>4s} | {'Van':>6s} | {'DelShf':>6s} | {'LocRep':>6s} | {'D3+D5':>6s} | {'D3+D2':>6s} | {'D5-Van':>7s} | {'W/L vs Van':>10s} | {'D5>DS/DS>D5':>11s}")
for pt in sorted(stats.keys()):
    s = stats[pt]
    n = s["n"]
    print(f"{pt:15s} | {n:4d} | {s['van']/n*100:5.2f}% | {s['ds']/n*100:5.2f}% | {s['lsr']/n*100:5.2f}% | {s['d5']/n*100:5.2f}% | {s['d2']/n*100:5.2f}% | {(s['d5']-s['van'])/n*100:+6.2f}% | {s['wins_d5_van']:4d} / {s['loss_d5_van']:<4d} | {d5_gt_ds[pt]:4d} / {ds_gt_d5[pt]:<4d}")

# Also inspect failure decision types
fail_dec = Counter()
for r in v10_rows:
    sid = int(r["sample_id"])
    pt = get_ptype(sid)
    ev = r["arms"]["ours_d3_d5_rope4096"]["eval"]
    if not ev["behavior_correct"]:
        fail_dec[(pt, "dec_ok" if ev.get("decision_correct") else "dec_wrong")] += 1
print("\n=== D5 REMAINING 98 FAILURES BREAKDOWN ===")
for k, v in sorted(fail_dec.items()):
    print(f"  {k}: {v}")
print("D5 fail by (type, n_d3_spans):", dict(sorted(d5_fail_nspans.items())))
