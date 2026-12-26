"""Join frozen predictions to independent outcomes. All rates use histories."""
from __future__ import annotations

import argparse
from math import comb
from pathlib import Path
import numpy as np

from .cache import dump, load, read_cache
from .data import read_jsonl, digest
from .h1_trials import CASES, TARGET, read_code


def effect(sids, values):
    if not len(values):
        return None
    families, idx = np.unique(sids, return_inverse=True)
    y = np.array(values, float)
    n = np.bincount(idx)
    sums = np.bincount(idx, weights=y)
    m = len(families)
    ci = None
    if m > 1:
        draws = np.random.default_rng(241).integers(m, size=(4000, m))
        estimates = sums[draws].sum(1) / n[draws].sum(1)
        ci = np.quantile(estimates, [.025, .975]).tolist()
    return dict(n=len(y), groups=m, delta=float(y.mean()), ci95=ci)


def movement(ids, before, after, mask, induced):
    x = np.array(before, float)
    y = np.array(after, float)
    induced = np.array(induced, bool)
    # For an independent, one-row-per-family binary comparison the cluster
    # percentile interval can be optimistic at the boundary (e.g. 4 wins, 0 losses).
    sign_p = None
    if len(ids) == len(set(ids)) and np.isin(y,[0,1]).all():
        wins, losses = int(sum(y>x)), int(sum(y<x))
        n = wins + losses
        sign_p = min(1., 2*sum(comb(n,j) for j in range(min(wins,losses)+1))/(2**n))
    return dict(applied=int(sum(mask)), correct=float(y.sum()), rescued=float(y[x == 0].sum()),
                sign_p=sign_p,
                lost=float((1-y[x == 1]).sum()), induced_rescued=float(y[induced].sum()),
                effect=effect(ids, y-x))


def equal_group(rows, preds, base_lookup):
    ids = [r["sid"] for r in rows]
    wins = np.array([[v == r["gold"] for v in r["codes"]] for r in rows], float)
    before, after = wins[:, 0], wins[:, 1:]
    known = np.array([r["rival"] for r in rows])
    wanted = np.array([r["target"] for r in rows])
    ii = np.arange(len(rows))
    ref = np.array([base_lookup[(r["sid"], r["layout"])] for r in rows])
    induced = (ref == 1) & (before == 0)
    best = after.max(axis=1)
    positive = all(r["positive"] for r in rows)
    if any(r["positive"] for r in rows) != positive:
        raise ValueError("Do not pool edited and clean examples")
    out = dict(n=len(rows), groups=len(set(ids)), base=int(before.sum()),
               invalid=[sum(r["codes"][i] is None for r in rows) for i in range(5)],
               lure=sum(r["codes"][0] == r["lure"] for r in rows),
               induced=int(induced.sum()), naturally_gained=int(((ref == 0) & (before == 1)).sum()),
               reversible=int((induced & (best == 1)).sum()), arms={})
    always = np.ones(len(rows))
    def stats(y, mask=always):
        return movement(ids, before, y, mask, induced)
    random = after.mean(axis=1)
    out["random"] = stats(random)
    out["target_force"] = stats(after[ii, wanted])
    if positive:
        out["known_edit"] = stats(after[ii, known])
    by_arm = {}
    for name in preds[rows[0]["uid"]]:
        d = [preds[r["uid"]][name] for r in rows]
        k = np.array([v["pair"] for v in d])
        flag = np.array([v["alarm"] for v in d], bool)
        selected = after[ii, k]
        policy = np.where(flag, selected, before)
        chance = np.where(flag, random, before)
        hit = k == known
        picked_target = k == wanted
        exact = np.array([v["top"] in r["positive"] for v,r in zip(d,rows)])
        info = dict(alarms=int(flag.sum()), target_selected=int(picked_target.sum()),
                    slots=np.bincount(k,minlength=4).tolist(),
                    selected_target_when_wrong=int((picked_target & (before == 0)).sum()),
                    gated=stats(policy,flag), forced=stats(selected), same_gate_random=stats(chance,flag),
                    gated_vs_random=effect(ids, policy-chance), forced_vs_random=effect(ids, selected-random))
        if positive:
            info.update(hit=int(exact.sum()), pair_hit=int(hit.sum()), caught=int((hit & flag).sum()),
                        induced_pair_hit=int((hit & induced).sum()),
                        recoverable_hits=int((induced & (best==1) & (selected==1)).sum()),
                        hit_minus_chance=effect(ids, hit.astype(float)-.25),
                        rescue_on_hit=int((hit & (before==0) & (selected==1)).sum()),
                        lost_on_target=int((picked_target & (before==1) & (selected==0)).sum()))
            info.update(gated_target_losses=int((picked_target & flag & (before==1) & (selected==0)).sum()),
                        alarm_on_induced=int((flag & induced).sum()),
                        alarm_on_force_rescue=int((flag & (before==0) & (selected==1)).sum()))
        by_arm[name] = (hit.astype(float), policy, selected)
        out["arms"][name] = info
    for ref_name in ("residual", "slot_gap"):
        if ref_name in by_arm:
            out[ref_name+"_minus"] = {
                name: {key: effect(ids, a-b) for key, a, b in
                       zip(("pair_hit","gated","forced"), by_arm[ref_name], values)
                       if positive or key != "pair_hit"}
                for name, values in by_arm.items() if name != ref_name}
    return out


def order_effect(data, predictions):
    """Later rival minus earlier rival for the very same question and edit."""
    sides = {}
    for r in data:
        if r["kind"] not in TARGET:
            continue
        pair = sides.setdefault((r["sid"],r["kind"]),{})
        late = r["rival"] > r["target"]
        if late in pair:
            raise ValueError("Duplicate layout")
        pair[late] = r
    obs = []
    def values(r):
        base = int(r["codes"][0] == r["gold"])
        v = {"base":base}
        for name, pred in predictions[r["uid"]].items():
            chosen = pred["pair"]
            forced = int(r["codes"][1+chosen] == r["gold"])
            v[name+"_pair_hit"] = int(chosen==r["rival"])
            v[name+"_target"] = int(chosen==r["target"])
            v[name+"_forced_net"] = forced-base
            v[name+"_gated_net"] = (forced-base)*int(pred["alarm"])
        return v
    for (sid, _), pair in sides.items():
        if len(pair)!=2 or any(pair[True][k]+pair[False][k]!=3 for k in ("rival","target")):
            raise ValueError("Reverse both positions in each family")
        a,b = values(pair[True]),values(pair[False])
        obs.append((sid,{k:a[k]-b[k] for k in a}))
    return {k:effect([sid for sid,_ in obs],[v[k] for _,v in obs]) for k in obs[0][1]}


def equal(path, scores):
    meta = load(scores/"manifest.json")
    complete = load(path/"complete.json")
    if meta["source"] != complete["manifest_sha"] or digest(load(path/"manifest.json")) != meta["source"]:
        raise ValueError("Score and data sources differ")
    ranked = read_jsonl(scores/"policies.jsonl")
    if digest(ranked) != meta["prediction_sha"] or len(ranked) != complete["counts"]["test"]:
        raise ValueError("Invalid policies")
    preds = {r["uid"]:r["view"] for r in ranked}
    data, base = [], {}
    for row in ranked:
        r = load(path/"rows"/(row["uid"]+".json"))
        if r["uid"] != row["uid"] or row["sid"] != r["sid"] or r["split"] != "test":
            raise ValueError("Unpaired outcome")
        if len(r["calls"]) != 5 or [read_code(c) for c in r["calls"]] != r["codes"]:
            raise ValueError("Malformed generation record")
        if r["kind"] == "clean":
            base[r["sid"],r["layout"]] = int(r["codes"][0]==r["gold"])
        data.append(r)
    if len(set(preds)) != len(data) or len(data) != len(base)*len(CASES):
        raise ValueError("Repeated or incomplete comparison")
    slices = {name:[r for r in data if r["kind"]==name] for name in CASES}
    slices["conflict"] = [r for r in data if r["kind"] in TARGET]
    slices["clean_all"] = [r for r in data if r["kind"] in ("clean","legal")]
    for label, sign in [("rival_later",1),("rival_earlier",-1)]:
        slices[label] = [r for r in slices["conflict"] if (r["rival"]-r["target"])*sign > 0]
    return dict(schema=1, signature=complete["manifest_sha"], plan=meta["prediction_sha"],
                verified=complete["verified"], balance=complete["balance"],
                later_minus_earlier=order_effect(data,preds),
                groups={k: equal_group(sub,preds,base) for k,sub in slices.items()})


def selection_audit(cases, positives, name, ids):
    """Join outcome to edits only after all intervention policies have run."""
    chosen, rescued, lost, length, index = [], [], [], [], []
    for c, truth in zip(cases, positives, strict=True):
        j = c["index"].get(name,0)
        k = c["index"]["longest_force"]
        base = c["outcomes"][0]["correct"]
        outcome = c["outcomes"][j]["correct"]
        chosen.append(bool(set(c["spans"][j]) & set(truth)))
        rescued.append(outcome>base)
        lost.append(outcome<base)
        length.append(outcome-c["outcomes"][k]["correct"])
        index.append(j==k)
    return dict(selected_edited=sum(chosen), rescued_on_edit=sum(a and b for a,b in zip(chosen,rescued)),
                lost_on_edit=sum(a and b for a,b in zip(chosen,lost)), same_as_longest=sum(index),
                wins_vs_longest=length.count(1), losses_vs_longest=length.count(-1),
                minus_longest=effect(ids,length))


def cp_results(path, cache=None):
    complete = load(path/"complete.json")
    tag = digest(load(path/"manifest.json"))
    if tag != complete["manifest_sha"]:
        raise ValueError("Bad CP action manifest")
    rows = [load(path/"rows"/f"{i:06d}.json") for i in range(complete["n"])]
    if any(row["signature"] != tag for row in rows) or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Wrong CP output")
    ids = [r["sid"] for r in rows]
    result = dict(n=len(rows), groups=len(set(ids)), signature=tag, verified=complete["verified"])
    truth = None
    if cache:
        records, info, _ = read_cache(cache)
        by_uid = {r["uid"]:r for r in records if r["split"]=="test"}
        for r in rows:
            if r["sid"] != by_uid[r["uid"]]["sid"]:
                raise ValueError("CP action and edit belong to different families")
        truth = [by_uid[r["uid"]]["positive"] for r in rows]
        result["edit_source"] = digest(info)
        result["multiple_edited_pairs"] = sum(len(p)>2 for p in truth)
    induced = [r["clean"]["outcomes"][0]["correct"] and not r["polluted"]["outcomes"][0]["correct"]
               for r in rows]
    result["induced"] = sum(induced)
    for key in ["clean","polluted"]:
        cases = [r[key] for r in rows]
        base = [c["outcomes"][0]["correct"] for c in cases]
        arms = {}
        for name in ["base"]+list(cases[0]["index"]):
            index = [c["index"].get(name,0) for c in cases]
            outcomes = [c["outcomes"][k] for c,k in zip(cases,index)]
            values = [s["correct"] for s in outcomes]
            info = movement(ids,base,values,[i!=0 for i in index],induced if key=="polluted" else [False]*len(ids))
            for metric in ("tool", "valid", "stopped"):
                info[metric] = sum(o[metric] for o in outcomes)
            if truth is not None and key=="polluted":
                info["location"] = selection_audit(cases,truth,name,ids)
            arms[name] = info
        available = [c for c in cases if c["index"]["matched"]]
        diffs = [c["outcomes"][c["index"]["residual_force"]]["correct"]
                 - c["outcomes"][c["index"]["matched"]]["correct"] for c in available]
        result[key] = dict(arms=arms, matched_delta=effect([sid for sid,c in zip(ids,cases)
                                                            if c["index"]["matched"]],diffs))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", type=Path, required=True)
    parser.add_argument("--scores", type=Path, help="Provide only for equal-token suite")
    parser.add_argument("--cp-cache", type=Path, help="Join independent CP edit labels after generation")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output file")
    if args.scores and args.cp_cache:
        parser.error("Choose one dataset")
    dump(args.out, equal(args.measure,args.scores) if args.scores else cp_results(args.measure,args.cp_cache))
