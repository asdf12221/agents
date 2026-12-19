"""External behavioral checks on existing H123 pairs. No calls to a live environment."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from binding_screen import decode, freeze, greedy, model_for
from datasets_h123 import lines, load
from design import digest, file_hash
from pollution_report import estimates
from pollution_run import checkpoint


def pairs(path):
    data = defaultdict(dict)
    for r in lines(path):
        if r["split"] != "test":
            continue
        k = (r["dataset"], r["group"], r["key"])
        if r["condition"] in data[k]:
            raise ValueError("duplicate variant")
        data[k][r["condition"]] = r
    for k, group in sorted(data.items()):
        if "clean" not in group or len(group) < 2:
            raise ValueError("expected clean and changed histories")
        yield k, group


def render(tok, task, messages):
    return tok.apply_chat_template(
        messages,
        tools=task["tools"] or None,
        tokenize=True,
        enable_thinking=False,
        add_generation_prompt=True,
    )


def variants(tok, dataset, group):
    c = group["clean"]
    for r in group.values():
        if r["tools"] != c["tools"] or r.get("gold") != c.get("gold"):
            raise ValueError("changed gold or tool contract")
    ids = {name: render(tok, r, r["messages"]) for name, r in group.items()}
    status = "not_applicable"
    if dataset == "context":
        # Move the entire annotated insertion to two existing call boundaries.
        # This changes chronology. Treat as a sensitivity check only.
        p = group["polluted"]
        a, b = min(p["events"]) - 1, max(p["events"]) + 1
        raw = c["messages"]
        delta = p["messages"][a:b]
        if p["messages"][:a] + p["messages"][b:] != raw or p["events"] != list(range(a + 1, b, 2)):
            raise ValueError("not a paired insertion")
        valid = [i for i, m in enumerate(raw) if m.get("tool_calls") and m["role"] == "assistant"]
        status = "insufficient_boundaries"
        if len(valid) > 1:
            early, late = [render(tok, c, raw[:i] + delta + raw[i:]) for i in (valid[0], valid[-1])]
            status = "token_mismatch"
            if early != late and Counter(early) == Counter(late):
                ids.update(relocated_early=early, relocated_late=late)
                status = "matched"
    return ids, status


def correct(text, gold):
    def unique(x):
        if len(dict(x)) != len(x):
            raise ValueError("duplicate keys")
        return dict(x)

    t = text.strip()
    if not (t.startswith("<tool_call>") and t.endswith("</tool_call>")):
        return 0
    try:
        obj = json.loads(t[len("<tool_call>") : -len("</tool_call>")], object_pairs_hook=unique)
        args = gold["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        return int(
            isinstance(obj, dict)
            and obj.get("name") == gold["tool_name"]
            and obj.get("arguments") == args
        )
    except (ValueError, TypeError):
        return 0


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=192)
    p.add_argument("--n", type=int)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    meta = dict(
        model=a.model,
        limit=a.limit,
        device=a.device,
        n=a.n,
        audit=a.audit,
        data=file_hash(a.input),
        code=file_hash(__file__),
        template=digest(tok.chat_template),
    )
    freeze(a.out, meta)
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    model = None if a.audit else model_for(a.model, a.device)
    count = Counter()
    acc = defaultdict(lambda: defaultdict(list))
    for i, ((ds, group, k), arms) in enumerate(pairs(a.input)):
        if a.n is not None and i >= a.n:
            break
        out = a.out / f"{i:05d}.json"
        if not out.exists():
            gold = arms["clean"].get("gold") or {}
            ids, state = variants(tok, ds, arms)
            res = dict(
                key=digest(k),
                group=digest(group),
                status=state,
                lengths={k: len(v) for k, v in ids.items()},
            )
            if (
                not {"tool_name", "arguments"} <= gold.keys()
                or gold.get("decision", "CALL_TOOL") != "CALL_TOOL"
            ):
                res["skip"] = "no_call_gold"
            elif not a.audit:
                if max(map(len, ids.values())) + a.limit > model.config.max_position_embeddings:
                    res["skip"] = "overflow"
                else:
                    res["exact"] = {
                        tag: correct(decode(tok, greedy(model, x, a.limit, eos, 512)), gold)
                        for tag, x in ids.items()
                    }
            checkpoint(out, res)
        r = load(out)
        count[r["status"]] += 1
        if "skip" in r:
            count[r["skip"]] += 1
        if "exact" in r:
            x = r["exact"]
            task = acc[ds, group]
            for tag, val in x.items():
                task[tag + "/exact"].append(val)
                if tag != "clean":
                    task[tag + "/damage"].append(int(x["clean"] and not val))
                    task[tag + "/recovery"].append(int(not x["clean"] and val))
                    task[tag + "/net_loss"].append(x["clean"] - val)
            if "relocated_early" in x:
                task["relocated_early_minus_late"].append(x["relocated_early"] - x["relocated_late"])
    if not count:
        raise ValueError("no paired test examples")
    summary = {
        ds: estimates(
            [
                {k: float(np.mean(v)) for k, v in group.items()}
                for (name, g), group in acc.items()
                if ds == name
            ]
        )
        for ds in {x[0] for x in acc}
    }
    checkpoint(a.out / "summary.json", dict(coverage=dict(count), estimates=summary))
    print(a.out, count)


if __name__ == "__main__":
    main()
