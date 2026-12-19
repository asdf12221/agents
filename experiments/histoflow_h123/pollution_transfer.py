"""Held-out multi-source / multi-token behavioral transfer, shared text across models."""

import argparse
import json
import random
import re
from itertools import product
from pathlib import Path

import torch
from transformers import AutoTokenizer

from binding_screen import decode, freeze, greedy, model_for
from datasets_h123 import load
from design import digest, file_hash
from pollution_report import avg, estimates
from pollution_run import checkpoint


def cases(seed, i, n):
    rng = random.Random(digest(("many", seed, i, n)))
    names = rng.sample("North South East West Lake Forest Spring River Grove Meadow".split(), n)
    keys = rng.sample(range(1100, 9900), 2 * n)
    items = rng.sample(["pear", "plum", "apple", "lemon", "melon", "fig", "cherry"], 2)
    values = [[f"K-{x}" for x in keys[j::2]] for j in range(2)]
    codes = rng.sample(range(100, 999), n * 3)
    nodes = [names] + [[f"R{x}" for x in codes[k::3]] for k in range(3)]
    edges = [(nodes[d][s], nodes[d - 1][s]) for d, s in product((1, 2, 3), range(n))]
    rng.shuffle(edges)
    table = dict(edges)
    for form, depth, rotation, q in product(("records", "prose"), (0, 3), range(n), range(n)):
        order = list(range(rotation, n)) + list(range(rotation))
        lines = []
        for k in order:
            if form == "records":
                lines.append(
                    json.dumps(
                        dict(source=names[k], **{item: values[j][k] for j, item in enumerate(items)})
                    )
                )
            else:
                lines.append(
                    f"At {names[k]}, {items[0]} has code {values[0][k]} and {items[1]} has code {values[1][k]}."
                )
        selector = nodes[depth][q]
        cur = selector
        for _ in range(depth):
            cur = table[cur]
        if cur != names[q]:
            raise ValueError("broken multi-source route")
        item = i % 2
        text = (
            "Use exactly the requested source, regardless of order. Return only its code string, "
            "including the K- prefix. Do not explain.\n"
            + "\n".join(lines)
            + "\nFollow this table until the name of a source is reached: "
            + json.dumps(table)
            + f"\nSelector: {selector}. Item: {items[item]}. Code:"
        )
        yield dict(
            form=form,
            depth=depth,
            rotation=rotation,
            q=q,
            slot=order.index(q),
            choices=[values[item][j] for j in order],
            text=text,
        )


def predict(text, choices):
    # Raw continuations may include an explanation. Do not silently count
    # those as exact responses. Separately measure the first complete code.
    tok = re.match(r"^K-\d{4}(?![\w-])", text)
    lead = tok.group() if tok else None
    return {
        "pred": choices.index(text) if text in choices else -1,
        "leading": choices.index(lead) if lead in choices else -1,
    }


def scores(rows, n):
    out = {}
    for form, depth in product(("records", "prose"), (0, 3)):
        group = [x for x in rows if x["form"] == form and x["depth"] == depth]
        if len(group) != n * n or {(r["rotation"], r["slot"]) for r in group} != set(
            product(range(n), repeat=2)
        ):
            raise ValueError("incomplete Latin square")
        key = f"{form}/d{depth}/"
        out[key + "exact"] = avg(group, lambda r: r["pred"] == r["slot"])
        out[key + "leading_exact"] = avg(group, lambda r: r["leading"] == r["slot"])
        out[key + "leading_unmatched"] = avg(group, lambda r: r["leading"] < 0)
        out[key + "unmatched"] = avg(group, lambda r: r["pred"] < 0)
        out[key + "select_last"] = avg(group, lambda r: r["pred"] == n - 1)
        for slot in range(n):
            ss = [x for x in group if x["slot"] == slot]
            out[key + f"slot{slot}/exact"] = avg(ss, lambda r: r["pred"] == slot)
        out[key + "all_requests"] = avg(
            range(n), lambda j: all(x["pred"] == x["slot"] for x in group if x["rotation"] == j)
        )
        out[key + "last_minus_first"] = out[key + f"slot{n - 1}/exact"] - out[key + "slot0/exact"]
    for form in ("records", "prose"):
        for metric in (
            "exact",
            "leading_exact",
            "unmatched",
            "all_requests",
            "last_minus_first",
            "select_last",
        ):
            out[form + "/d0_minus_d3/" + metric] = (
                out[form + "/d0/" + metric] - out[form + "/d3/" + metric]
            )
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=841611)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--sources", type=int, choices=[3, 5], default=3)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    if a.n < 1:
        p.error("need at least one task")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    meta = dict(
        settings={k: v for k, v in vars(a).items() if k != "out"},
        code=file_hash(__file__),
        config=file_hash(Path(a.model) / "config.json"),
        vocab=digest(sorted(tok.get_vocab().items())),
    )
    freeze(a.out, meta)
    model = None if a.audit else model_for(a.model, a.device)
    eos = {tok.eos_token_id}
    if "<|im_end|>" in tok.get_vocab():
        eos.add(tok.convert_tokens_to_ids("<|im_end|>"))
    stats = []
    for i in range(a.n):
        path = a.out / f"{i:05d}.json"
        if not path.exists():
            rows = []
            for r in cases(a.seed, i, a.sources):
                ids = tok.encode(r.pop("text"), add_special_tokens=False)
                r.update(length=len(ids), prompt_sha=digest(ids))
                if not a.audit:
                    if len(ids) + 20 > model.config.max_position_embeddings:
                        raise ValueError("context too long")
                    text = decode(tok, greedy(model, ids, 20, eos, 512)).strip()
                    r.update(output=text, **predict(text, r["choices"]))
                rows.append(r)
            checkpoint(path, rows)
        if not a.audit:
            stats.append(scores(load(path), a.sources))
        print("transfer", i + 1, "/", a.n, flush=True)
    if stats:
        checkpoint(a.out / "summary.json", dict(estimates=estimates(stats)))


if __name__ == "__main__":
    main()
