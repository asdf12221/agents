"""All comparisons live inside a base task; no selection on model output."""

import copy
import itertools
from .keys import key
from types import SimpleNamespace

from design import digest
from dynamics.collect import inputs
from pollution_design import encode
from pollution_intervene import donor_index


def grid(tok, args, i):
    cfg = SimpleNamespace(seed=args.seed, gap=args.gap, style=args.style, part="trace")
    raw = inputs(tok, cfg, i)
    wanted = "code" if i % 2 == 0 else "flag"
    out = []
    for meta, ids, events, pair, task in raw:
        if meta["cue"] != "none" and args.part != "bridge":
            continue
        if args.part != "track" and meta["alt"] != i % 2:
            continue
        for schema in ("code", "flag"):
            t = copy.deepcopy(task)
            fields = [schema, "flag" if schema == "code" else "code", "mark"]
            spec = t["tools"][-1]["function"]["parameters"]
            spec["properties"] = {k: spec["properties"][k] for k in fields}
            spec["required"] = fields
            t["schema_first"] = schema
            other, spans = encode(tok, t, args.style)
            if (other == ids) != (schema == wanted) or len(other) != len(ids) or spans != events:
                raise ValueError("Template ignores schema order or changes coordinates")
            m = dict(
                meta,
                schema=schema,
                prompt_sha=digest(other),
                semantic=digest((t["messages"], t["tools"])),
            )
            out.append((m, other, spans, pair, t))
    if len({row[0]["prompt_sha"] for row in out}) != len(out):
        raise ValueError("Duplicate stimuli")
    return out


def donor_keys(m, index):
    for a, b, c in itertools.product((1, -1), repeat=3):
        q, v, o = donor_index(m["q"], m["v"], m["o"], a, b, c)
        cue = "rewire" if a < 0 and m["d"] == 3 else "none"
        idx = key(dict(m, q=q, v=v, o=o, cue=cue))
        z = index[idx]
        if (z["source"] == m["source"], z["gold"] == m["gold"], q * o == m["q"] * m["o"]) != (
            a > 0,
            b > 0,
            c > 0,
        ):
            raise ValueError("Donor factors are confounded")
        yield "".join("+" if x == 1 else "-" for x in (a, b, c)), idx
