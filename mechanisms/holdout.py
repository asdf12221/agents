"""Secondary readout on the last half of the task families."""

import numpy as np
from dynamics.probes import predict
from .keys import pairs


def heldout(groups, items, p):
    cut = len(groups) // 2
    if cut < 4:
        return []
    records = []
    for d in (0, 3):
        rows = [r for group in groups for r in group if r["d"] == d and r["ok"]]
        train = np.array([r["family"] < cut for r in rows], bool)
        if len({r["family"] for r in rows if r["family"] < cut}) < 4 or train.all():
            continue
        test = [r for r in rows if r["family"] >= cut]
        gold = [int(r["gold"]) - 1 for r in rows]
        target = np.column_stack(([r["source"] == "A" for r in rows], np.eye(9)[gold]))
        for layer_index, tag in enumerate(("pre", "pivot", "after", "final")):
            x = np.asarray([r["projection"][layer_index] for r in rows], dtype=float)
            pred = predict([x], target, train)
            for r, v in zip(test, pred):
                r.setdefault("oof", {})[tag] = dict(
                    source=float(v[0]), margin=float(v[int(r["gold"])] - v[int(r["foil"])])
                )
        for i in range(cut, len(groups)):
            vals = items[i]
            for tag in ("pre", "pivot", "after", "final"):
                g = [r for r in groups[i] if r["d"] == d]
                use = [r for r in g if r["ok"]]
                if not use:
                    continue
                k = f"d{d}/probe/{tag}"
                src = [(r["oof"][tag]["source"] > 0.5) == (r["source"] == "A") for r in use]
                digit = [r["oof"][tag]["margin"] > 0 for r in use]
                vals[k + "/source"] = float(np.mean(src))
                vals[k + "/digit"] = float(np.mean(digit))
                for s in (1, 2):
                    rates = []
                    for schema in ("code", "flag"):
                        ab = [
                            (a, b)
                            for a, b in pairs(g)
                            if a["slot"] == s and a["schema"] == schema and a["ok"] and b["ok"]
                        ]
                        if ab:
                            rates.append(
                                np.mean(
                                    [
                                        min(a["oof"][tag]["margin"], b["oof"][tag]["margin"]) > 0
                                        for a, b in ab
                                    ]
                                )
                            )
                    if len(rates) == 2:
                        vals[k + f"/s{s}"] = float(np.mean(rates))
            pre = f"d{d}/probe/"
            if all(pre + t + "/" + s in vals for t in ("pivot", "final") for s in ("s1", "s2")):
                vals[pre + "slot_change"] = (vals[pre + "final/s1"] - vals[pre + "pivot/s1"]) - (
                    vals[pre + "final/s2"] - vals[pre + "pivot/s2"]
                )
                vals[pre + "readout_change"] = (
                    vals[pre + "pivot/digit"] - vals[pre + "pre/digit"]
                ) - (vals[pre + "pivot/source"] - vals[pre + "pre/source"])
        records.extend(
            dict(family=r["family"], prompt_sha=r["prompt_sha"], **r["oof"]) for r in test
        )
    return records
