"""Fit one conditional flow per edge, with family-level held-out calibration."""
from collections import Counter, defaultdict
import numpy as np
import torch

from .trajectory_probe import STAGES
from .flow_model import RoleFlowModel
from .eval_role import compute_auroc
from . import MID_GRID

EDGES = {STAGES[j-1]+"_to_"+STAGES[j]: (j-1,j) for j in range(1,len(STAGES))}
CONTROLS = {"T_endpoint": (1,4), "R_joint": (1,4), "value_only": (None,4)}


def references(rows):
    groups = defaultdict(list)
    for r in rows:
        m = r["meta"]
        groups[m["family"],m["view"],m["v"],m["o"]].append(r)
    normal = []
    for group in groups.values():
        n = len(group[0]["meta"]["values"])
        if sorted(r["meta"]["target"] for r in group) != list(range(n)):
            raise ValueError("Incomplete request-switch group")
        if all(r["choice"] == "correct" and r["stops"] for r in group) and len(
                {tuple(r["prefix"]) for r in group}) == 1:
            normal.extend(group)
    ids = sorted({r["meta"]["family"] for r in normal})
    split = max(0, len(ids)-max(1,round(len(ids)*.2)))
    return tuple([r for r in normal if r["meta"]["family"] in sub]
                 for sub in (ids[:split],ids[split:]))


def feature(row, i, name, gain=False):
    a,b = (EDGES | CONTROLS)[name]
    def state(j):
        x = row["states"][j][i]
        if gain:
            return (torch.tensor([l["gain"][i] for l in row["mlp"][j]]),)
        return x["s"], x["d"]
    if a is None:
        return dict(target=state(b))
    if name == "R_joint":
        u,v = state(a),state(b)
        return dict(target=(torch.cat([u[0],v[0]]), *u[1:], *v[1:]))
    context = state(a)
    if name in EDGES:
        context = (*context, row["request"])
    return dict(context=context, target=state(b))


def indexed(rows):
    for r in rows:
        if r["stops"]:
            for i in range(len(r["states"][0])):
                yield r,i


def train(rows, name, gain, epochs, seed):
    examples = [dict(event_rec=feature(r,i,name,gain), role=int(i!=r["meta"]["target"]),
                     field_id=0) for r,i in indexed(rows)]
    return RoleFlowModel.fit(examples, epochs=epochs, seed=seed)


@torch.no_grad()
def velocity(net, events):
    """Vectorized vel_mid, identical antithetic draws for both role hypotheses."""
    z = torch.stack([net.proj.transform(e) for e in events])
    eps = torch.randn(8,z.size(1),generator=torch.Generator().manual_seed(2578402))
    eps = torch.cat([eps,-eps])
    scores = []
    for role in (0,1):
        cond = torch.stack([net._cond_for(e,role,0) for e in events]).repeat_interleave(16,0)
        loss = 0
        for t in MID_GRID:
            x = ((1-t)*eps + t*z[:,None]).flatten(0,1)
            v = net.net(x, torch.full((len(x),1),t),cond).reshape(len(z),16,-1)
            loss += (v-(z[:,None]-eps)).square().sum(-1).mean(1)
        scores.append(loss/len(MID_GRID))
    return torch.stack(scores,1).numpy()


def score(net, rows, name, gain, cnf_steps):
    label = ("gain_" if gain else "")+name
    pairs = list(indexed(rows))
    for start in range(0,len(pairs),128):
        batch = pairs[start:start+128]
        events = [feature(r,i,name,gain) for r,i in batch]
        if cnf_steps:
            scores = [z["cnf_nll"] for z in net.score_many(events,0,cnf_steps)]
            raw = [(s["use"],s["compete"]) for s in scores]
        else:
            raw = velocity(net,events)
        for (r,i),(u,c) in zip(batch,raw):
            if not np.isfinite([u,c]).all():
                raise ValueError("Nonfinite flow output")
            r.setdefault("scores",{}).setdefault(label,[]).append(
                dict(use=float(u),compete=float(c),gap=float(c-u)))


def calibrate(cal, rows, names):
    """Scale raw differences after subtraction; preserve tail order."""
    stats = {}
    for name in names:
        ref = [r["scores"][name][i]["gap"] for r,i in indexed(cal) if i!=r["meta"]["target"]]
        lo,mid,hi = np.quantile(ref,[.25,.5,.75]).tolist()
        scale = max(hi-lo,1e-6)
        stats[name] = dict(median=mid,iqr=hi-lo,n=len(ref))
        for r,i in indexed(cal+rows):
            s = r["scores"][name][i]
            s["z"] = (s["gap"]-mid)/scale
    for r,i in indexed(cal+rows):
        r.setdefault("matrix",[]).append([r["scores"][name][i]["z"] for name in EDGES])
    maxima = defaultdict(list)
    for r,i in indexed(cal):
        if i != r["meta"]["target"]:
            maxima[r["meta"]["family"]].append(max(r["matrix"][i]))
    threshold = float(np.quantile([max(v) for v in maxima.values()], .9))
    for r in rows:
        if r["stops"]:
            r["first_above"] = [next((j+1 for j,v in enumerate(x) if v>threshold),None)
                                for x in r["matrix"]]
    return dict(reference=stats,threshold=threshold,calibration_families=len(maxima))


def risks(r, name):
    if name == "peak":
        return [max(x) for x in r["matrix"]]
    return [x["gap"] for x in r["scores"][name]]


def rank_credit(scores, target):
    best = max(scores.values())
    return float(scores[target]==best)/sum(v==best for v in scores.values())


def evaluate(rows, snapshot=False):
    report = {}
    for view in sorted({r["meta"]["view"] for r in rows}):
        all_rows = [r for r in rows if r["meta"]["view"]==view]
        usable = [r for r in all_rows if r["stops"] and r["choice"] in ("correct","rival")]
        stats = dict(total=len(all_rows),families=len({r["meta"]["family"] for r in all_rows}),
                     outcomes=dict(Counter(r["choice"] for r in all_rows)),
                     missing=sum(not r["stops"] for r in all_rows), binary=len(usable),
                     rivals=sum(r["choice"]=="rival" for r in usable),methods={})
        report[view] = stats
        if not usable:
            continue
        for name in ["peak",*usable[0]["scores"]]:
            labels, known, blind, hits, changed = [], [], [], [], []
            strata = defaultdict(list)
            for r in usable:
                m = r["meta"]
                s = risks(r,name)
                labels.append(int(r["choice"]=="rival"))
                blind.append(sorted(s)[-2])
                competitors = {i:v for i,v in enumerate(s) if i!=m["target"]}
                known.append(max(competitors.values()))
                strata[m["target"],m["o"]].append((labels[-1],known[-1]))
                if len(s)>2 and r["choice"]=="rival":
                    pool = dict(enumerate(s)) if snapshot else competitors
                    hits.append(rank_credit(pool,r["selected"]))
                if m.get("changed") is not None:
                    changed.append(rank_credit(dict(enumerate(s)),m["changed"]))
            weight, total = 0, 0
            for bucket in strata.values():
                y,x = zip(*bucket)
                w = sum(y)*(len(y)-sum(y))
                if w:
                    total += w*compute_auroc(y,x)
                    weight += w
            alarms_zero = [int(k > 0.0) for k in known]
            clean_fpr_zero = float(np.mean(alarms_zero)) if stats["rivals"] == 0 else None
            acc_zero = float(np.mean([int(a == y) for a, y in zip(alarms_zero, labels)])) if stats["rivals"] > 0 else None
            stats["methods"][name] = dict(
                known_auc=None if snapshot else compute_auroc(labels,known),
                stratified_auc=total/weight if weight and not snapshot else None,
                comparable_pairs=None if snapshot else weight,
                second_highest_auc=compute_auroc(labels,blind),
                acc_at_zero=None if snapshot else acc_zero,
                clean_fpr_at_zero=None if snapshot else clean_fpr_zero,
                clean_alarms_at_zero=int(sum(alarms_zero)) if (stats["rivals"] == 0 and not snapshot) else None,
                copied_hit1=float(np.mean(hits)) if hits else None, copied_n=len(hits),
                changed_hit1=float(np.mean(changed)) if changed else None, changed_n=len(changed))
    return report
