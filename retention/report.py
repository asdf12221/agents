"""Offline estimands. Resample whole tasks jointly across all cells, arms and models."""

import csv
from collections import Counter, defaultdict
import numpy as np
from mechanisms.stats import read, write, state
from mechanisms.keys import pairs, key
from .plan import ARMS, selected, validate, windows


def control(x, y):
    return ((x + y) / 2, (y - x) / 2, min(x, y))


def path(a, b, p, n):
    xs = a["trajectory"]
    ys = b["trajectory"]
    if len(xs) != len(ys) or len(xs) != 1 + 2 * (n - 1 - p):
        raise ValueError("Unexpected sublayer count")
    s = [state(x, y) for x, y in zip(xs, ys)]
    bx, rx, cx = control(xs[0], ys[0])
    by, ry, cy = control(xs[-1], ys[-1])
    on = s[0] == "both"
    final = s[-1] == "both"
    intermediate = "both" in s[2:-1:2]
    dropped = any(t != "both" for t in s[2:-1:2])
    event = (
        ("lost" if not final else "recovered" if dropped else "maintained")
        if on
        else ("acquired" if final else "transient" if intermediate else "absent")
    )
    out = dict(
        start=s[0],
        end=s[-1],
        event=event,
        p_both=on,
        f_both=final,
        B0=bx,
        R0=rx,
        C0=cx,
        B1=by,
        R1=ry,
        C1=cy,
        dB=by - bx,
        dAbsR=abs(ry) - abs(rx),
        dC=cy - cx,
    )
    for win, layers in windows(p, n).items():
        if win == "all":
            continue
        for i, op in enumerate(("attn", "mlp")):
            steps = [2 * (j - p) - 1 + i for j in layers]
            for idx, label in enumerate(("B", "AbsR", "C")):

                def val(k):
                    u = control(xs[k], ys[k])[idx]
                    return abs(u) if idx == 1 else u

                out[f"{win}_{op}_d{label}"] = sum(val(k) - val(k - 1) for k in steps)
    return out


def both(x, y):
    return int(x["choice"] == y["choice"] == "correct")


def factorial(x, y, sx, sy):
    # Convert from request-specific signs to early-value minus late-value.
    return dict(
        state_effect=(x + y - sx - sy) / 4,
        cache_effect=(x + y + sx + sy) / 4,
        interaction=(x - y - sx + sy) / 4,
        swap_transfer=float((np.sign(x) + np.sign(y) - np.sign(sx) - np.sign(sy)) / 4),
        swap_double_flip=int(min(x, y) > 0 and max(sx, sy) < 0),
        swap_both=int(min(sx, sy) > 0),
        swap_reverse=int(max(sx, sy) < 0),
    )


def record(a, b, meta):
    valid = a["ok"] and b["ok"] and a["pre"] == b["pre"]
    z = {k: a[k] for k in ("family", "schema", "d", "slot", "alt", "v", "o", "history")}
    z.update(
        eligible=valid,
        selected=selected(a) and a["reason"] != "legacy",
        actual=both(a, b),
        edited=bool(a["arms"]),
        candidate=int(all(r["choice"] in ("correct", "foil") for r in (a, b))),
        invalid=sum(r["choice"] == "invalid" for r in (a, b)) / 2,
        other=sum(r["choice"] == "other" for r in (a, b)) / 2,
    )
    if valid:
        z.update(path(a, b, meta["pivot"], meta["layers"]))
        z.update(factorial(a["margin"], b["margin"], a["swap"]["margin"], b["swap"]["margin"]))
        z["mass"] = min(r["mass"] for r in (a, b))
        z["key_prefix"] = a["pre"]
        z["code_rank"] = a.get("code_rank", int(a["schema"] == "flag"))
        z["opposed"] = int(z["state_effect"] * z["cache_effect"] < 0)
        z["state_larger"] = int(abs(z["state_effect"]) > abs(z["cache_effect"]))
        z["robust_start"] = z["C0"] > 0.25
    if z["selected"]:
        for arm in ARMS:
            # An ineligible pair is left unchanged, including any invalid outcome.
            x, y = (r["arms"].get(arm, r) for r in (a, b))
            z[arm] = both(x, y)
            z[arm + "_invalid"] = sum(r["choice"] == "invalid" for r in (x, y)) / 2
            z[arm + "_other"] = sum(r["choice"] == "other" for r in (x, y)) / 2
            for side, before, after in [("early", a, x), ("late", b, y)]:
                z[arm + "_" + side] = int(after["choice"] == "correct") - int(
                    before["choice"] == "correct"
                )
            if valid:
                newB, newR, _ = control(x["margin"], y["margin"])
                z[arm + "_effectB"] = newB - z["B1"]
                z[arm + "_effectAbsR"] = abs(newR) - abs(z["R1"])
                z[arm + "_effectC"] = min(x["margin"], y["margin"]) - z["C1"]
                z[arm + "_pref"] = int(min(x["margin"], y["margin"]) > 0)
    return z


class Estimates:
    def __init__(self, n):
        self.n = n
        self.d = defaultdict(lambda: np.zeros((n, 2)))

    def add(self, i, k, x):
        if not np.isfinite(x):
            raise ValueError(k)
        self.d[k][i] += (float(x), 1)

    def finish(self):
        if not self.d:
            return {}
        n = self.n
        rng = np.random.default_rng(49031)
        w = rng.multinomial(n, np.full(n, 1 / n), size=5000)
        res = {}
        keys = sorted(self.d)
        for start in range(0, len(keys), 96):
            names = keys[start : start + 96]
            a, b = np.array([self.d[k] for k in names]).T
            counts = w @ b
            draws = np.divide(w @ a, counts, where=counts > 0, out=np.full(counts.shape, np.nan))
            for j, k in enumerate(names):
                usable = draws[:, j][counts[:, j] > 0]
                num, den = a[:, j], b[:, j]
                families = int((den > 0).sum())
                item = dict(
                    mean=float(num.sum() / den.sum()),
                    pairs=int(den.sum()),
                    families=families,
                    positive=int((num > 0).sum()),
                    negative=int((num < 0).sum()),
                    valid_draws=len(usable),
                )
                if families >= 2 and len(usable) >= 4950:
                    item["ci95"] = np.quantile(usable, [0.025, 0.975]).tolist()
                    item["ci98_75"] = np.quantile(usable, [0.00625, 0.99375]).tolist()
                res[k] = item
        return res


def accumulate(est, z):
    base = f"d{z['d']}/s{z['slot']}/"

    def add(k, x):
        est.add(z["family"], base + k, x)

    for k in ("eligible", "actual", "invalid", "other", "candidate"):
        add(k, z[k])
        add(z["schema"] + "/" + k, z[k])
    if z["eligible"]:
        for k in (
            "state_effect",
            "cache_effect",
            "interaction",
            "swap_both",
            "swap_reverse",
            "swap_transfer",
            "swap_double_flip",
            "state_larger",
            "opposed",
        ):
            add(k, z[k])
            add(("P/" if z["p_both"] else "notP/") + k, z[k])
            add(z["event"] + "/" + k, z[k])
        for k in ("mass", "p_both", "f_both", "dB", "dAbsR", "dC"):
            add(k, z[k])
        add("low_mass", z["mass"] < 0.1)
        for label in ("lost", "recovered", "maintained", "acquired", "transient", "absent"):
            add("event/" + label, z["event"] == label)
        if z["p_both"]:
            add("P/retained", z["f_both"])
            add("P/actual", z["actual"])
            add("P/to_late", z["end"] == "late")
            add("P/recovered", z["event"] == "recovered")
            for k in (
                "dB",
                "dAbsR",
                "dC",
                *(
                    k
                    for k in z
                    if k.startswith(("near_", "far_"))
                    and k.endswith(("_dB", "_dAbsR", "_dC"))
                    and k.count("_") == 2
                ),
            ):
                add("P/" + k, z[k])
        else:
            add("notP/acquired", z["f_both"])
    if not z["selected"]:
        return
    add("edit_coverage", z["edited"])
    for name in ARMS:
        diff = z[name] - z["actual"]
        pre = "arms/" + name + "/"
        add(pre + "net", diff)
        add(pre + "invalid", z[name + "_invalid"] - z["invalid"])
        add(pre + "other", z[name + "_other"] - z["other"])
        for side in ("early", "late"):
            add(pre + side + "_net", z[name + "_" + side])
            add(pre + side + "_harm", int(z[name + "_" + side] < 0))
        add(pre + ("harm" if z["actual"] else "rescue"), abs(diff))
        if z["eligible"]:
            add(pre + "dC", z[name + "_effectC"])
            add(pre + "dB", z[name + "_effectB"])
            add(pre + "dAbsR", z[name + "_effectAbsR"])
            add(pre + "preference_net", z[name + "_pref"] - z["f_both"])
            add(pre + z["event"] + "_net", diff)
            if z["p_both"]:
                add(pre + "P_net", diff)
                add(pre + ("P_harm" if z["actual"] else "P_rescue"), abs(diff))
    for k, v in contrasts(z).items():
        add("itt/" + k, v)
        if z.get("p_both"):
            add("P/" + k, v)


def contrasts(z):
    result = {
        f"center_minus_{k}": z["center"] - z[k]
        for k in ("distractor", "noise", "amplify", "difference", "center_lock", "half", "actual")
    }
    for w in ("near", "far"):
        a, m = w + "_attn", w + "_mlp"
        result[w + "_specific"] = z[a] - z[a + "_noise"] - z[m] + z[m + "_noise"]
        result[w + "_free_minus_lock"] = z[a] - z[a + "_lock"]
    return result


def load(folder, hashes):
    meta = read(folder / "manifest.json")
    cfg = meta["settings"]
    if cfg["audit"] or hashes != meta["hashes"] or not meta["weights"]:
        raise ValueError("Need matching inference files")
    raw, table, parse, stop, reason = {}, {}, Counter(), Counter(), Counter()
    for i in range(cfg["n"]):
        rows = read(folder / f"{i:05d}.json")
        validate(rows, i, cfg)
        for r in rows:
            parse[r.get("parse", "fixed")] += 1
            stop[r.get("stop", "fixed")] += 1
            reason[r["reason"]] += 1
            raw[i, key(r)] = (
                r["semantic"],
                r["history"],
                r["gold"],
                r["foil"],
                r["rendered"] if cfg["protocol"] != "native" else None,
            )
        for a, b in pairs(rows):
            table[i, key(a)] = record(a, b, meta)
    return meta, raw, table, dict(parse=parse, stop=stop, reason=reason)


def save_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f,
            sorted(set().union(*(r.keys() for r in rows)) - {"key_prefix"}),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def gates(table, protocol):
    data = list(table.values())

    def frac(k):
        return sum(r[k] for r in data) / len(data)

    low = []
    for d in (0, 3):
        for s in (1, 2):
            for schema in ("code", "flag"):
                group = [z for z in data if (z["d"], z["slot"], z["schema"]) == (d, s, schema)]
                metric = "candidate" if protocol == "shared" else "eligible"
                if sum(z[metric] for z in group) < 0.95 * len(group):
                    low.append([d, s, schema])
    return dict(
        protocol=protocol,
        pairs=len(data),
        invalid=frac("invalid"),
        candidate_pairs=frac("candidate"),
        eligible=frac("eligible"),
        low_cells=low,
        behavior_gate=not low and protocol == "native",
        fixed_top_gate=not low and protocol == "shared",
    )


def report(folder, hashes):
    meta, _, table, quality = load(folder, hashes)
    cfg = meta["settings"]
    est = Estimates(cfg["n"])
    for z in table.values():
        accumulate(est, z)
    quality.update(gates(table, cfg["protocol"]))
    save_csv(folder / "pairs.csv", list(table.values()))
    write(folder / "summary.json", dict(quality=quality, metrics=est.finish()))
    print(folder, quality)


def compare(left, right, out, hashes):
    left_meta, lraw, lt, _ = load(left, hashes)
    r, rraw, rt, _ = load(right, hashes)
    cfg = left_meta["settings"]
    if (
        cfg != r["settings"]
        or lraw != rraw
        or cfg["protocol"] == "legacy"
        or left_meta["weights"] == r["weights"]
        or (left_meta["hf"], left_meta["torch"]) != (r["hf"], r["torch"])
    ):
        raise ValueError("Need distinct checkpoints on identical tasks, protocol and runtime")
    est = Estimates(cfg["n"])
    for k, a in lt.items():
        b = rt[k]
        base = f"d{a['d']}/s{a['slot']}/"

        def add(name, val):
            est.add(a["family"], base + name, val)

        ok = a["eligible"] and b["eligible"]
        add("actual", a["actual"] - b["actual"])
        add("common", ok)
        if a["selected"]:
            for name, v in contrasts(a).items():
                add("itt/" + name, v - contrasts(b)[name])
        if not ok:
            continue
        p = a["p_both"] and b["p_both"]
        add("common/P", p)
        add("common/F", int(a["f_both"]) - int(b["f_both"]))
        if p:
            if a["robust_start"] and b["robust_start"]:
                add("P/robust_actual", a["actual"] - b["actual"])
            if a["code_rank"] == b["code_rank"]:
                add("P/same_rank_actual", a["actual"] - b["actual"])
            add("P/state_larger", a["state_larger"] - b["state_larger"])
            add("P/swap_reverse", a["swap_reverse"] - b["swap_reverse"])
            add("P/swap_transfer", a["swap_transfer"] - b["swap_transfer"])
            if a["f_both"] and b["f_both"]:
                add("PF/double_flip", a["swap_double_flip"] - b["swap_double_flip"])
            add("P/actual", a["actual"] - b["actual"])
            add("P/retained", int(a["f_both"]) - int(b["f_both"]))
        elif not (a["p_both"] or b["p_both"]):
            add("notP/acquired", int(a["f_both"]) - int(b["f_both"]))
        if a["selected"]:
            for arm in ARMS:
                v = (a[arm] - a["actual"]) - (b[arm] - b["actual"])
                add("common/" + arm, v)
                if p:
                    add("P/" + arm, v)
    quality = [gates(t, cfg["protocol"]) for t in (lt, rt)]
    metrics = est.finish()
    support = all(x["behavior_gate"] for x in quality) and all(
        metrics[f"d{d}/s{s}/common"]["mean"] >= 0.95 for d in (0, 3) for s in (1, 2)
    )
    dest = out / "comparison" / left.name / (left.parent.name + "_minus_" + right.parent.name)
    dest.mkdir(parents=True, exist_ok=True)
    write(
        dest / "comparison.json",
        dict(left=left_meta, right=r, quality=quality, native_coverage_ok=support, metrics=metrics),
    )
    print(dest, quality)
