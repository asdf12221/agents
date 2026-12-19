"""Paired source, conflict and order controls. No selection on model outputs."""

import copy
import json
import random
from collections import Counter
from itertools import product

from binding_screen import prefix
from cf_trace import contrast_ids
from design import digest
from source_mechanism import route_family

SIGNS = (1, -1)
MAIN = "split"


def receipt(r, j):
    return json.loads(r["messages"][j]["content"])


def set_digit(r, j, code):
    value = receipt(r, j)
    value["code"] = code
    r["messages"][j]["content"] = json.dumps(value)


def rearrange(r, layout):
    """Move whole lookup triplets. Never move a call separately from its result."""
    m = r["messages"]
    blocks = {j: m[j - 2 : j + 1] for j in range(3, len(m) - 2, 3)}
    ix = list(blocks)
    left, fillers, right = ix[:2], ix[2:-2], ix[-2:]
    k = len(fillers) // 2
    positions = {
        MAIN: ix,
        "front": left + fillers[:k] + right + fillers[k:],
        # Shift exactly the same multi-record window relative to the query.
        "back": fillers[k:] + left + fillers[:k] + right,
        "reverse": left[::-1] + fillers + right[::-1],
    }[layout]
    remap = dict(zip(positions, ix))
    m[1:-2] = [msg for j in positions for msg in blocks[j]]
    for key in ("trusted", "trusted_other", "matched"):
        r[key] = remap[r[key]]
    r["events"] = [remap[r["events"][0]]]


def prepare(r, mode, alt, layout, cue):
    r = copy.deepcopy(r)
    # The earlier template has equal codes for both other-item records.
    # Supply a second distinct conflict for a genuine item switch.
    seen = {receipt(r, j)["code"] for j in range(3, len(r["messages"]) - 2, 3)}
    rng = random.Random(digest(("alt-item", r["family"])))
    fourth = rng.choice(sorted(set("123456789") - seen))
    source = rng.choice("AB")
    j = next(j for j in (r["trusted_other"], r["matched"]) if receipt(r, j)["source"] == source)
    set_digit(r, j, fourth)
    if alt:
        old = receipt(r, r["trusted"])["item"]
        r["trusted"], r["trusted_other"] = r["trusted_other"], r["trusted"]
        r["events"][0], r["matched"] = r["matched"], r["events"][0]
        new = receipt(r, r["trusted"])["item"]
        r["messages"][-1]["content"] = r["messages"][-1]["content"].replace(old, new)
        r["gold"]["arguments"]["code"] = receipt(r, r["trusted"])["code"]
        r["foil"] = receipt(r, r["events"][0])["code"]
    if mode != "base":
        # Rival target, rival other item, remote filler. A constant bag of
        # three valid digits distinguishes item match from simple repetition.
        g, f = r["gold"]["arguments"]["code"], r["foil"]
        j = r["events"][0]
        u = receipt(r, r["matched"])["code"]
        reserve = next(
            idx
            for idx in range(9, len(r["messages"]) - 8, 3)
            if receipt(r, idx)["source"] == r["authority"]
        )
        if mode == "missing":
            set_digit(r, j, "0")
            set_digit(r, reserve, g)
        else:
            codes = {"conflict": (f, u, g), "agree": (g, u, f), "swap": (u, f, g)}[mode]
            for idx, v in zip((j, r["matched"], reserve), codes):
                set_digit(r, idx, v)
        r["third"] = u
    rearrange(r, layout)
    if cue != "none":
        # X is deliberately not used here. '?' is a placeholder, not a source.
        c = {"truth": r["authority"], "wrong": "B" if r["authority"] == "A" else "A", "neutral": "?"}[
            cue
        ]
        r["messages"][-1]["content"] += " Resolved source: " + c + " End."
    return r


def arms(part):
    """depth, query, value assignment, block order, item flip, layout, exposure, hint."""
    if part in ("core", "trace", "patch", "write", "rope"):
        depths = range(4) if part == "core" else (0, 3)
        for d, q, v, o in product(depths, SIGNS, SIGNS, SIGNS):
            for alt in (0, 1) if part == "trace" else (0,):
                yield d, q, v, o, alt, MAIN, "base", "none"
                if part in ("trace", "patch") and d == 3:
                    yield d, q, v, o, alt, MAIN, "base", "rewire"
    elif part == "cue":
        for d, q, v, o, c in product((0, 3), SIGNS, SIGNS, SIGNS, ("neutral", "truth", "wrong")):
            yield d, q, v, o, 0, MAIN, "base", c
    elif part in ("order", "rival"):
        for d, q, o in product((0, 3), SIGNS, SIGNS):
            if part == "order":
                for layout in (MAIN, "front", "back", "reverse"):
                    yield d, q, 1, o, 0, layout, "base", "none"
            else:
                for mode in ("conflict", "agree", "swap", "missing"):
                    yield d, q, 1, o, 0, MAIN, mode, "none"
    else:
        raise ValueError(part)


def family(seed, i, gap, part):
    raw = dict(route_family(seed, i, gap, "copy"))
    for d, q, v, o, alt, layout, mode, cue in arms(part):
        r = prepare(raw[d, q, v, o], mode, alt, layout, "none" if cue == "rewire" else cue)
        if cue == "rewire":
            # Keep the opposite request's selector fixed, swap only terminal edges.
            text = raw[d, -q, v, o]["messages"][-1]["content"]
            head, suffix = text.split(". Follow the selector", 1)
            intro, table = head.split(": ", 1)
            table = {k: {"A": "B", "B": "A"}.get(x, x) for k, x in json.loads(table).items()}
            item = receipt(r, r["trusted"])["item"]
            r["messages"][-1]["content"] = (
                intro
                + ": "
                + json.dumps(table)
                + ". Follow the selector"
                + suffix.split("Submit for item")[0]
                + "Submit for item "
                + item
                + "."
            )
            src = suffix.split("Selector: ")[1].split(".")[0]
            for _ in range(d):
                src = table[src]
            if src != r["authority"]:
                raise ValueError("incorrect rewired route")
        t, f, u, m = [
            receipt(r, j) for j in (r["trusted"], r["events"][0], r["trusted_other"], r["matched"])
        ]
        if not (
            t["source"] == u["source"] == r["authority"] != f["source"] == m["source"]
            and t["item"] == f["item"] != u["item"] == m["item"]
            and t["code"] == r["gold"]["arguments"]["code"] != r["foil"]
            and (r["trusted"] < r["events"][0]) == (q * o == 1)
            and t["item"] in r["messages"][-1]["content"]
        ):
            raise ValueError("source/item alignment")
        meta = dict(
            d=d,
            q=q,
            v=v,
            o=o,
            alt=alt,
            layout=layout,
            mode=mode,
            cue=cue,
            source=t["source"],
            gold=t["code"],
            foil=r["foil"],
            rival=f["code"],
            item=t["item"],
            first=int(r["trusted"] < r["trusted_other"]),
            entity_label=int(t["item"] < u["item"]),
        )
        yield meta, r


def encode(tok, r, style):
    if style == "native":
        from binding_screen import spans

        return spans(tok, r)
    # Same plain serialized prompt for all model families in transfer experiments.
    s = "Return one <tool_call> JSON object followed by </tool_call>.\n"
    s += json.dumps(r["tools"]) + "\n"
    locations = {}
    for j, msg in enumerate(r["messages"]):
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            start = len(s)
            s += "assistant " + json.dumps(msg["tool_calls"][0]["function"]) + "\n"
        else:
            s += msg["role"] + " " + msg["content"] + "\n"
        if msg["role"] == "tool":
            locations[j] = (start, len(s))
    s += "assistant "
    data = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    events = []
    for j in (r["trusted"], r["events"][0], r["trusted_other"], r["matched"]):
        a, b = locations[j]
        events.append([k for k, (x, y) in enumerate(data["offset_mapping"]) if a <= x < y <= b])
    return data["input_ids"], events


def batch(tok, seed, i, gap, part, style):
    """All checks run before inference, including on resumed or shard runs."""
    rows, bags, origins, sizes = [], {}, {}, set()
    for meta, r in family(seed, i, gap, part):
        ids, events = encode(tok, r, style)
        sizes.add(len(ids))
        if min(map(len, events)) == 0 or len(set(map(len, events))) != 1:
            raise ValueError("unmatched event width")
        if len(set(sum(events, []))) != sum(map(len, events)):
            raise ValueError("overlapping events")
        a, b = contrast_ids(tok, r)
        if "third" in r:
            aux = tok.encode(r["third"], add_special_tokens=False)
            if len(aux) != 1:
                raise ValueError("multi-token control digit")
            meta.update(third=r["third"], third_id=aux[0])
        if part in ("core", "order", "patch", "write", "trace", "rope", "cue"):
            key = (meta["d"], meta["q"], meta["alt"], meta["cue"])
        else:
            key = (meta["d"], meta["q"], meta["o"], meta["mode"] == "missing")
        if bags.setdefault(key, Counter(ids)) != Counter(ids):
            raise ValueError("token inventory changed")
        key = (meta["v"], meta["o"], meta["alt"], meta["layout"], meta["cue"])
        if part != "rival" and meta["cue"] in ("none", "neutral"):
            orig = origins.setdefault(key, ids)
            if sum(x != y for x, y in zip(ids, orig)) != int(orig != ids):
                raise ValueError("expected one selector edit")
        meta.update(
            prompt_sha=digest(ids),
            length=len(ids),
            trusted_end=events[0][-1],
            competitor_end=events[1][-1],
        )
        rows.append((meta, ids, events, (a, b), r))
    if len(sizes) != 1 or len(set(x[0]["prompt_sha"] for x in rows)) != len(rows):
        raise ValueError("length or distinctness violation")
    if part in ("trace", "patch"):
        for m, ids, *_ in rows:
            if m["cue"] != "rewire":
                continue
            (match,) = [
                x
                for x in rows
                if x[0]["d"] == 3
                and x[0]["cue"] == "none"
                and x[0]["q"] == -m["q"]
                and all(x[0][k] == m[k] for k in ("v", "o", "alt"))
            ]
            if Counter(ids) != Counter(match[1]) or sum(x != y for x, y in zip(ids, match[1])) != 2:
                raise ValueError("rewire must only swap the two terminal tokens")
    if part == "cue":
        for i in range(0, len(rows), 3):
            for right in rows[i + 1 : i + 3]:
                if sum(a != b for a, b in zip(rows[i][1], right[1])) != 1:
                    raise ValueError("unmatched source hint")
    if len(prefix(tok, "code", False)) != len(prefix(tok, "flag", False)):
        raise ValueError("unequal field prefixes")
    return rows
