"""Join the three compact reports on preassigned task keys. No model or torch needed."""

import argparse
from pathlib import Path
from itertools import product, combinations
import csv
import json
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(folder):
    out = {}
    with (folder / "pairs.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            k = (int(r["family"]), r["schema"], int(r["v"]), int(r["o"]), r["layout"])
            if k in out:
                raise ValueError("Repeated task variant")
            out[k] = r
    return out


def equal_base(a, b):
    for k in (
        "history",
        "source",
        "gold",
        "foil",
        "actual",
        "early_choice",
        "late_choice",
        "eligible",
        "R",
        "B",
        "prefix",
    ):
        if a.get(k, "") != b.get(k, ""):
            raise ValueError("Mismatched natural baseline " + k)


def join(root, stage):
    folders = [root / (stage + "-" + s) for s in ("gain", "layout", "separate")]
    manifests = list(map(lambda f: read(f / "manifest.json"), folders))
    meta = manifests[0]
    for m in manifests:
        if any(
            m[k] != meta[k]
            for k in (
                "hashes",
                "weights",
                "vocab",
                "template",
                "torch",
                "hf",
                "configs",
            )
        ) or any(
            m["settings"][k] != v for k, v in meta["settings"].items() if k != "study"
        ):
            raise ValueError("Mixed experiments")
    n = meta["settings"]["n"]
    gain, layout, separate = map(rows, folders)
    result = {}
    for key in product(range(n), ("code", "flag"), (1, -1), (1, -1)):
        w, b = (*key, "wide"), (*key, "back")
        a, u, v = gain[w], separate[w], separate[b]
        equal_base(a, u)
        equal_base(layout[w], u)
        equal_base(layout[b], v)
        loss = int(u["actual"]) - int(v["actual"])
        z = dict(
            family=key[0],
            schema=key[1],
            v=key[2],
            o=key[3],
            loss=loss,
            history=u["history"],
            back_history=v["history"],
            treatable=int(a["treated"]) * int(u["treated"]) * int(v["treated"]),
        )
        for name in (
            "S_plus",
            "M_minus",
            "pm",
            "So_plus",
            "Mo_minus",
            "Sd_plus",
            "Md_minus",
        ):
            n1, n2 = (int(r[name + "_net"]) for r in (u, v))
            z[name + "_closure"] = n2 - n1
            z[name + "_back"] = n2
            z[name + "_wide"] = n1
        for name, r in [("gain", a), ("layout", layout[w])]:
            fields = (
                ("mlp_excess", "first_late", "first_early", "mediated")
                if name == "gain"
                else ("mid_shift", "content_specific", "phase_specific", "fixed_shift")
            )
            for field in fields:
                if r.get(field):
                    z[field] = float(r[field])
        result[key] = z
    return result, n


def summarize(rows, n):
    weights = np.random.default_rng(49031).multinomial(n, np.full(n, 1 / n), 5000)
    result = {}
    for group in ["assigned", "lost", "maintained", "gained", "unchanged"]:
        data = [x for x in rows if group == "assigned" or x.get("group") == group]
        for k in sorted(set().union(*(x.keys() for x in data)) - {"family", "v", "o"}):
            values = [
                (x["family"], x[k]) for x in data if isinstance(x.get(k), (float, int))
            ]
            if not values:
                continue
            a = np.zeros((n, 2))
            for i, y in values:
                a[i] += (y, 1)
            num, den = (weights @ a).T
            entry = dict(
                pairs=len(values),
                families=int((a[:, 1] > 0).sum()),
                mean=float(a[:, 0].sum() / len(values)),
            )
            if entry["families"] >= 2 and (den > 0).sum() >= 4950:
                entry["ci95"] = np.quantile(
                    num[den > 0] / den[den > 0], [0.025, 0.975]
                ).tolist()
            result[group + "/" + k] = entry
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/controlprobe"))
    p.add_argument("--stage", required=True, choices=["smoke", "pilot", "validate"])
    p.add_argument("--models", nargs="+", required=True)
    a = p.parse_args()
    joined = {}
    for model in a.models:
        name = Path(model).resolve().name
        folder = a.out / name
        data, n = join(folder, a.stage)
        joined[name] = data
        base = rows(folder / (a.stage + "-separate"))
        for key, z in data.items():
            z["group"] = {1: "lost", -1: "gained"}.get(
                z["loss"],
                "maintained" if int(base[(*key, "wide")]["actual"]) else "unchanged",
            )
        dest = folder / (a.stage + "-joined")
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "pairs.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(
                f, fieldnames=sorted(set().union(*(r.keys() for r in data.values())))
            )
            w.writeheader()
            w.writerows(data.values())
        (dest / "summary.json").write_text(
            json.dumps(summarize(data.values(), n), allow_nan=False), encoding="utf8"
        )
        print(dest, len(data), flush=True)
    for left, right in combinations(joined, 2):
        delta = []
        for key, x in joined[left].items():
            y = joined[right][key]
            if (x["history"], x["back_history"]) != (y["history"], y["back_history"]):
                raise ValueError("Non-identical cross-model history")
            diff = {
                k: x[k] - y[k]
                for k in x.keys() & y.keys()
                if isinstance(x[k], (int, float))
            }
            diff.update(
                family=x["family"], common_treated=min(x["treatable"], y["treatable"])
            )
            delta.append(diff)
        dest = a.out / "comparison" / (a.stage + "-joined") / (left + "_minus_" + right)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "comparison.json").write_text(
            json.dumps(summarize(delta, n), allow_nan=False), encoding="utf8"
        )


if __name__ == "__main__":
    main()
