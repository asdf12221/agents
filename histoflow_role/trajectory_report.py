"""Post-hoc diagnostics. No selected or target event is passed back to the flow."""
from collections import defaultdict
import numpy as np
from .trajectory_flow import risks
from .trajectory_probe import STAGES
from .eval_role import compute_auroc


def describe(rows):
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if not r["stops"]:
            continue
        m = r["meta"]
        for k, layers in enumerate(r["mlp"]):
            for j, layer in enumerate(layers):
                for i,gain in enumerate(layer["gain"]):
                    role = "requested" if i==m["target"] else "alternative"
                    if i==r["selected"]:
                        role = "copied_rival"
                    key = (m["view"], r["choice"], role, STAGES[k], layer["layer"])
                    entry = cells[key]
                    entry["family"].append(m["family"])
                    entry["rounded"].append(layer["rounded"][i])
                    x = r["states"][k][i]["s"].reshape(-1,5)[j]
                    entry["relative_write"].append(float(x[4]))
                    entry["log_write"].append(float(x[3]))
                    if not layer["rounded"][i]:
                        entry["gain"].append(gain)
                        if layer["signed"] is not None:
                            a = layer["signed"][i]
                            entry["signed"].append(a[i]-np.mean([v for t,v in enumerate(a) if t!=i]))
    return [dict(view=v,choice=c,event=role,stage=s,layer=j,
                 families=len(set(z["family"])),n=len(z["family"]),
                 rounded=sum(z["rounded"]),signed_n=len(z["signed"]),
                 **{name:float(np.mean(z[name])) if z[name] else None
                    for name in ("relative_write","log_write","gain","signed")})
            for (v,c,role,s,j),z in sorted(cells.items())]


def matched(rows):
    """Match Clean0/1 by requested side before comparing to Back."""
    def key(r):
        return tuple(r["meta"][k] for k in ("family","v","o","target"))
    lookup = {key(r):r for r in rows if r["meta"]["view"]=="clean"+str(r["meta"]["target"])
              and r["choice"]=="correct" and r["stops"]}
    pairs = [(lookup[key(r)],r) for r in rows if r["meta"]["view"]=="back" and r["stops"]
             and r["choice"] in ("correct","rival") and key(r) in lookup
             and r["prefix"]==lookup[key(r)]["prefix"]]
    y = [int(b["choice"]=="rival") for _,b in pairs]
    table = dict(n=len(y),rivals=sum(y),families=len({key(b)[0] for _,b in pairs}),methods={})
    if not pairs:
        return table
    for name in ["peak",*pairs[0][0]["scores"]]:
        estimates = {}
        for col,tag in enumerate(["clean","back"]):
            s = [risks(pair[col],name)[1-key(pair[col])[3]] for pair in pairs]
            estimates[tag] = compute_auroc(y,s)
            strata = defaultdict(list)
            for pair,label,x in zip(pairs,y,s):
                strata[key(pair[0])[2:]].append((label,x))
            total = weight = 0
            for data in strata.values():
                labels,scores = zip(*data)
                w = sum(labels)*(len(data)-sum(labels))
                if w:
                    total += w*compute_auroc(labels,scores)
                    weight += w
            estimates[tag+"_stratified"] = total/weight if weight else None
        table["methods"][name] = estimates
    return table
