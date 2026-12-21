"""Input selection is independent of predictions. Each item contains two opposite requests."""

from collections import Counter
from copy import deepcopy
from itertools import product
from mechanisms.keys import check, key, pairs
from retention.plan import selected

STAGES = {"smoke": (1, 1815101), "pilot": (64, 1815102), "validate": (192, 1815103)}
STUDIES = ("natural", "source")


def layouts(m, study):
    if m["slot"] != 1:
        return ()
    if study == "natural":
        return ("wide",) if m["d"] == 0 or selected(m) else ()
    if m["alt"] != m["family"] % 2 or m["d"] != 0:
        return ()
    return ("wide", "front", "back")


def assignment(i, study):
    result = set()
    for s, d, t, v, o in product(("flag", "code"), (0, 3), (0, 1), (1, -1), (1, -1)):
        m = dict(family=i, d=d, schema=s, slot=1, alt=t, v=v, o=o, q=o, cue="none")
        for layout in layouts(m, study):
            result.add((layout, key(m)))
    return result


def moved(tok, row, layout):
    from design import digest
    from pollution_design import rearrange, encode
    from binding_screen import decode

    m, ids, events, tokenpair, task = deepcopy(row)
    if layout != "wide":
        rearrange(task, layout)
        new, spans = encode(tok, task, "native")
        if Counter(new) != Counter(ids) or len(new) != len(ids):
            raise ValueError("Relocation changed prompt inventory")
        for old, span in zip(events, spans):
            if [ids[j] for j in old] != [new[j] for j in span]:
                raise ValueError("Relocation changed evidence bytes")
        ids, events = new, spans
    if any(decode(tok, [v]) != m[k] for k, v in zip(("gold", "foil"), tokenpair)):
        raise ValueError("Single digit required")
    if (min(events[0]) < min(events[1])) != (m["q"] * m["o"] == 1):
        raise ValueError("Wrong source orientation")
    # Keep only current coordinates and hashes.
    for k in ("trusted_start", "rival_start", "target_tokens", "layout"):
        m.pop(k, None)
    m.update(
        layout=layout,
        history=digest(task["messages"][:-1]),
        semantic=digest((task["messages"], task["tools"])),
        prompt_sha=digest(ids),
        coords=[min(x) for x in events],
    )
    return m, ids, events, tokenpair, task


def tasks(tok, a, i, maxlen):
    from mechanisms.design import grid
    from pollution_run import groups

    a.style = "native"
    rows = grid(tok, a, i)
    check([r[0] for r in rows], i, "track")
    cut = groups(rows)[0]
    index = {key(row[0]): row for row in rows}
    items = {}
    for x, y in pairs([r[0] for r in rows]):
        for layout in layouts(x, a.study):
            ab = [moved(tok, index[key(m)], layout) for m in (x, y)]
            left, r = ab
            if (
                left[0]["history"] != r[0]["history"]
                or left[0]["gold"] != r[0]["foil"]
                or [j for j, (u, v) in enumerate(zip(left[1], r[1])) if u != v] != [cut]
            ):
                raise ValueError("Selector must be the only changed token")
            if max(map(max, left[2])) >= cut or len(left[1]) + a.limit > maxlen:
                raise ValueError("Invalid context boundary")
            items[layout, key(x)] = ab
        if "back" in layouts(x, a.study):
            coords = {
                t: items[t, key(x)][0][0]["coords"][:2]
                for t in ("wide", "front", "back")
            }
            (e, late), (u, v), (s, t) = coords.values()
            if not (e == u < s and v < t == late and v - u == t - s and v > s):
                raise ValueError(f"Unbalanced distance manipulation: {coords}")
    for (layout, k), ab in items.items():
        m = ab[0][0]
        donor = items[layout, key(dict(m, o=-m["o"], q=-m["q"]))]
        for r, t in zip(ab, reversed(donor)):
            if (
                any(r[0][k] != t[0][k] for k in ("source", "item", "gold", "foil", "q"))
                or r[1][cut:] != t[1][cut:]
            ):
                raise ValueError("Order donor changed the question or answer")
    if set(items) != assignment(i, a.study):
        raise ValueError("Task inventory mismatch")
    return cut, items


def causal(m):
    return m["alt"] == m["family"] % 2 and not m["d"]


def ident(row):
    return row["meta"]["layout"], key(row["meta"])


def signature(ab):
    return [
        [x[0][k] for k in ("semantic", "history", "source", "gold", "foil")] for x in ab
    ]
