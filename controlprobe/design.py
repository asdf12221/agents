"""Frozen assignments. The three main studies share a task seed, not independent samples."""

from collections import Counter
from copy import copy, deepcopy
from itertools import product
from competition.design import tasks, signature
from design import digest
from pollution_design import encode, rearrange, receipt, set_digit

STAGES = {"smoke": (1, 2041101), "pilot": (64, 2041102), "validate": (192, 2041103)}
MAIN = ("gain", "layout", "separate")
CELLS = tuple(product(("code", "flag"), (1, -1), (1, -1)))


def grid(tok, a, i, limit):
    arg = copy(a)
    arg.study = "source"
    cut, items = tasks(tok, arg, i, limit)
    data = {(loc, k[0], k[5], k[6]): ab for (loc, k), ab in items.items()}
    if set(data) != {(loc, *key) for loc in ("wide", "front", "back") for key in CELLS}:
        raise ValueError("Incomplete physical design")
    return cut, data


def rebuild(tok, row, t, m):
    ids, events = encode(tok, t, "native")
    if len(ids) != len(row[1]):
        raise ValueError("Prompt boundary moved")
    m.update(
        history=digest(t["messages"][:-1]),
        semantic=digest((t["messages"], t["tools"])),
        prompt_sha=digest(ids),
        coords=[min(x) for x in events],
    )
    pair = []
    for k in ("gold", "foil"):
        (token,) = tok.encode(m[k], add_special_tokens=False)
        pair.append(token)
    return m, ids, events, pair, t


def mirror(tok, row, target):
    """Reverse only the remote, irrelevant lookup triplets before placing the same windows."""
    t = deepcopy(row[-1])
    messages = t["messages"]
    ids = list(range(3, len(messages) - 2, 3))[2:-2]
    if not ids or set(ids) & {
        t["trusted"],
        t["events"][0],
        t["trusted_other"],
        t["matched"],
    }:
        raise ValueError("Invalid filler split")
    triplets = [messages[i - 2 : i + 1] for i in ids]
    for i, triplet in zip(ids, reversed(triplets)):
        messages[i - 2 : i + 1] = triplet
    if target[0]["layout"] != "wide":
        rearrange(t, target[0]["layout"])
    out = rebuild(tok, row, t, dict(target[0], layout="rev_" + target[0]["layout"]))
    if (
        out[2] != target[2]
        or Counter(out[1]) != Counter(target[1])
        or out[1] == target[1]
        or any([out[1][j] for j in e] != [target[1][j] for j in e] for e in target[2])
    ):
        raise ValueError("Filler control failed")
    return out


def transplant(tok, row, mapping):
    t = deepcopy(row[-1])
    for j in [t["trusted"], t["events"][0]]:
        set_digit(t, j, mapping[receipt(t, j)["code"]])
    m = dict(row[0], gold=mapping[row[0]["gold"]], foil=mapping[row[0]["foil"]])
    t["gold"]["arguments"]["code"] = m["gold"]
    t["foil"] = m["foil"]
    return rebuild(tok, row, t, m)


def check_twins(ab, cut):
    a, b = ab
    if (
        a[0]["history"] != b[0]["history"]
        or list(a[3]) != list(reversed(b[3]))
        or [j for j, (s, t) in enumerate(zip(a[1], b[1])) if s != t] != [cut]
        or max(map(max, a[2])) >= cut
    ):
        raise ValueError("Selector drift")


def prepare(tok, a, i, limit):
    cut, data = grid(tok, a, i, limit)
    donor_cut = None
    donors = {}
    if a.study == "layout":
        for (layout, *k), ab in list(data.items()):
            data[("rev_" + layout, *k)] = [
                mirror(tok, row, ref) for row, ref in zip(data[("wide", *k)], ab)
            ]
    if a.study == "separate":
        other = copy(a)
        other.seed += 30000
        donor_cut, donors = grid(tok, other, i, limit)

        def codes(d):
            return {x[0]["gold"] for ab in d.values() for x in ab}

        candidates = sorted(set("123456789") - codes(data))
        old = sorted(codes(donors))
        if len(old) != 2:
            raise ValueError("Inconsistent candidate assignment")
        mapping = dict(
            zip(
                old,
                candidates[i % len(candidates) :] + candidates[: i % len(candidates)],
            )
        )
        donors = {
            k: [transplant(tok, r, mapping) for r in ab] for k, ab in donors.items()
        }
        if codes(donors) & codes(data):
            raise ValueError("Donor leaked target digits")
        for k, ab in donors.items():
            check_twins(ab, donor_cut)
            if ab[0][0]["history"] == data[k][0][0]["history"]:
                raise ValueError("Repeated donor")
    for ab in data.values():
        check_twins(ab, cut)
    return cut, data, donor_cut, donors


def entry(ab, donor=None):
    return dict(
        meta=ab[0][0], signature=signature(ab) + (signature(donor) if donor else [])
    )


def cell(m):
    return m["layout"], m["schema"], m["v"], m["o"]
