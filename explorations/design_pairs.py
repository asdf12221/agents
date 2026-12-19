"""Matched X/Y histories for the exploratory branches. No outcome-based filtering."""

from collections import Counter
from itertools import product

from cf_trace import contrast_ids
from design import digest
from pollution_design import encode, prepare, receipt, set_digit
from source_mechanism import route_family

SIGNS = (1, -1)
KEYS = ("d", "q", "v", "o", "alt", "slot", "cue")


def cells(part):
    items = (0,) if part == "anchor" else (0, 1)
    cues = ("neutral", "truth", "wrong") if part == "cue" else ("none",)
    return product((0, 3), SIGNS, SIGNS, SIGNS, items, (1, 2), cues)


def anchor(task, first):
    """Keep X fixed. Swap the same-source Y with an opposite-source filler around X."""
    m = task["messages"]
    triplets = {i: m[i - 2 : i + 1] for i in range(3, len(m) - 2, 3)}
    ids = list(triplets)
    middle = ids[2:-2]
    blocks = []
    for block in (ids[:2], ids[-2:]):
        x, y = block if block[0] in (task["trusted"], task["events"][0]) else block[::-1]
        z = next(j for j in middle if receipt(task, j)["source"] != receipt(task, x)["source"])
        middle.remove(z)
        blocks.append([z, x, y] if first else [y, x, z])
    order = blocks[0] + middle + blocks[1]
    if len(order) != len(ids):
        raise ValueError("order and ids length mismatch")
    remap = dict(zip(order, ids))
    m[1:-2] = [msg for j in order for msg in triplets[j]]
    for k in ("trusted", "trusted_other", "matched"):
        task[k] = remap[task[k]]
    task["events"] = [remap[task["events"][0]]]


def family(part, seed, i, gap):
    raw = dict(route_family(seed, i, gap, "copy"))
    for d, q, v, o, alt, slot, cue in cells(part):
        base = raw[d, q, v, o]
        xslot = 3 - slot if alt else slot
        if part == "anchor":
            layout = "split"
        else:
            first = base["trusted"] < base["trusted_other"]
            layout = "split" if first == (xslot == 1) else "reverse"
        task = prepare(base, "base", alt, layout, cue)
        if part == "anchor":
            anchor(task, slot == 1)
        # The base generator swaps the X digits under v. Balance Y as well, even
        # when X is queried, so changing the query never changes a history token.
        if v < 0:
            a, b = (
                (task["trusted"], task["events"][0])
                if alt
                else (task["trusted_other"], task["matched"])
            )
            x, y = receipt(task, a)["code"], receipt(task, b)["code"]
            set_digit(task, a, y)
            set_digit(task, b, x)
        ids = [task["trusted"], task["events"][0], task["trusted_other"], task["matched"]]
        t, f, u, h = [receipt(task, j) for j in ids]
        if not (
            t["source"] == u["source"] == task["authority"] != f["source"] == h["source"]
            and t["item"] == f["item"] != u["item"] == h["item"]
            and t["item"] in task["messages"][-1]["content"]
            and len({z["code"] for z in (t, f, u, h)}) == 4
            and (ids[0] < ids[1]) == (q * o > 0)
            and (ids[0] < ids[2]) == (ids[1] < ids[3]) == (slot == 1)
        ):
            raise ValueError("Unmatched item, order, or authority")
        task["gold"]["arguments"]["code"] = t["code"]
        task["foil"] = f["code"]
        meta = dict(
            family=i,
            d=d,
            q=q,
            v=v,
            o=o,
            alt=alt,
            slot=slot,
            xslot=xslot,
            cue=cue,
            layout=layout,
            mode=part,
            source=t["source"],
            item=t["item"],
            gold=t["code"],
            foil=f["code"],
            history=digest(task["messages"][:-1]),
        )
        yield meta, task


def batch(tok, part, seed, i, gap, style):
    rows = []
    bags, histories, selector, hints, coords, digits = {}, {}, {}, {}, {}, {}

    def same(table, key, val, description):
        if table.setdefault(key, val) != val:
            raise ValueError(f"Mismatch in {description}, family {i} key {key}")

    for m, task in family(part, seed, i, gap):
        ids, e = encode(tok, task, style)
        if len(set(map(len, e))) != 1 or not e[0] or len(set(sum(e, []))) != sum(map(len, e)):
            raise ValueError("Unmatched or overlapping event spans")
        d, q, v, o, alt, slot, cue = (m[k] for k in KEYS)
        same(histories, (v, o, m["xslot"]), m["history"], "physical history")
        same(bags, (d, q, alt, cue), Counter(ids), "token inventory")
        same(digits, (v, o, alt, slot, q), (m["gold"], m["foil"]), "candidate identity")
        if part == "anchor":
            same(coords, (d, q, v, o), e[:2], "fixed X token coordinates")
        if cue in ("none", "neutral"):
            ref = selector.setdefault((v, o, alt, slot), ids)
            expected = int(d != 0 or q != 1)
            if len(ref) != len(ids) or sum(a != b for a, b in zip(ref, ids)) != expected:
                raise ValueError("Expected one selector edit")
        if part == "cue":
            key = (d, q, v, o, alt, slot)
            prev = hints.setdefault(key, [])
            if any(len(ref) != len(ids) or sum(a != b for a, b in zip(ref, ids)) != 1 for ref in prev):
                raise ValueError("Expected one hint edit")
            prev.append(ids)
        m.update(
            prompt_sha=digest(ids),
            length=len(ids),
            target_tokens=digest(e[:2]),
            trusted_start=e[0][0],
            rival_start=e[1][0],
            width=len(e[0]),
        )
        rows.append((m, ids, e, contrast_ids(tok, task), task))
    if len(set(m["length"] for m, *_ in rows)) != 1 or len(
        {m["prompt_sha"] for m, *_ in rows}
    ) != len(rows):
        raise ValueError("Unbalanced lengths or duplicate prompts")
    for (v, o, alt, slot, q), (a, b) in digits.items():
        if digits[v, o, alt, slot, -q] != (b, a) or digits[-v, o, alt, slot, q] != (b, a):
            raise ValueError("Request/value swap failed")
    return rows
