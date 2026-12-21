"""One history, two opposite requests. Keep native and forced-prefix endpoints distinct."""

from copy import copy
from collections import defaultdict
from competition.metrics import signed
from recovery.bridge import fixed
from recovery.intervene import observe, eligible
from recovery.metrics import outcome
from retention.observe import prepare
from .design import entry


def native(ctx, ab, cut, p, donor=None):
    row = entry(ab, donor)
    if ctx is None:
        return row, None
    ctx.start(ab[0][1], cut)
    pair = observe(ctx, ab, p)
    row.update(
        base=[x.r for x in pair], eligible=eligible(pair), arms={}, fixed={}, diag={}
    )
    return row, pair


def forced(ctx, ab, cut, p, pre=None):
    if pre is None:
        m = dict(ab[0][0])
        prepare(ctx.tok, (m, *ab[0][1:]), "shared")
        pre = m["fixed"]
    local = copy(ctx)
    local.cache = None
    local.start(ab[0][1], cut)
    if len(ab[0][1]) + len(pre) > ctx.model.config.max_position_embeddings:
        raise ValueError("Forced prefix too long")
    return fixed(local, ab, p, pre)


def run_pairs(pair, fn):
    out = defaultdict(list)
    for side, obs in enumerate(pair):
        obs.position()
        for name, r in fn(obs, side).items():
            out[name].append(r)
    return dict(out)


def flatten(row, names):
    m = row["meta"]
    z = {
        k: m[k]
        for k in (
            "family",
            "schema",
            "o",
            "v",
            "alt",
            "layout",
            "history",
            "gold",
            "foil",
            "source",
        )
    }
    b = row["base"]
    actual = outcome(b)
    z.update(
        eligible=int(row["eligible"]),
        treated=int(bool(row["arms"])),
        actual=actual,
        early_start=m["coords"][0],
        late_start=m["coords"][1],
        early_choice=b[0]["choice"],
        late_choice=b[1]["choice"],
        invalid=sum(x["choice"] == "invalid" for x in b) / 2,
        other=sum(x["choice"] == "other" for x in b) / 2,
        both_late=int((b[0]["choice"], b[1]["choice"]) == ("foil", "correct")),
        both_early=int((b[0]["choice"], b[1]["choice"]) == ("correct", "foil")),
    )
    if row["eligible"]:
        z.update(signed(b))
        z["prefix"] = ",".join(map(str, b[0]["pre"]))
    for name in names:
        edited = name in row["arms"]
        ends = row["arms"].get(name, b)
        v = outcome(ends)
        k = name + "_"
        z[k + "net"] = v - actual
        z[k + "rescue"] = int(v > actual)
        z[k + "harm"] = int(v < actual)
        for label in ["invalid", "other"]:
            z[k + label] = sum(x["choice"] == label for x in ends) / 2
        for side, x, y in zip(("early", "late"), b, ends):
            for op, old, new in [
                ("fix", "foil", "correct"),
                ("induce", "correct", "foil"),
            ]:
                z[k + op + "_" + side] = int(x["choice"] == old and y["choice"] == new)
        if edited:
            for field, num in signed(ends).items():
                z[k + field] = num - z[field]
            if "dose" in ends[0]:
                z[k + "dose"] = sum(sum(x["dose"]) for x in ends) / 2
    for name, ends in row["fixed"].items():
        for field, num in signed(ends).items():
            z["F_" + name + "_" + field] = num
    for k, v in row["diag"].items():
        if k in z:
            raise ValueError("Duplicate metric " + k)
        z[k] = v
    return z


def dose_gap(a, b):
    x = [v for r in a for v in r["dose"]]
    y = [v for r in b for v in r["dose"]]
    if len(x) != len(y) or not x:
        raise ValueError("Missing doses")
    return sum(abs(u - v) for u, v in zip(x, y)) / max(sum(x), sum(y), 1e-12)


def gap(z, k, up, down, ctrl_up, ctrl_down, fields):
    for f in fields:
        keys = [a + "_" + f for a in (up, down, ctrl_up, ctrl_down)]
        if all(x in z for x in keys):
            x, y, u, v = [z[a] for a in keys]
            z[k + "_" + f] = (x - y) - (u - v)
