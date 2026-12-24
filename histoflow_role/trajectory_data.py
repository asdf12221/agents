"""Native ChatML histories. Labels are kept outside the observation path."""
import json
import random
import re
from itertools import groupby

from action_control.tasks import STAGES, examples, unique
from datasets_h123 import controlled, tool, call
from measure import tokenize
from design import digest


def four(seed, i):
    """Synthetic four-way conflicts. Query every source in each order."""
    rng = random.Random(seed * 100000 + i)
    labels = rng.sample(list("ABCDEFGH"), 4)
    digits = rng.sample(list("123456789"), 4)
    tools = [tool("lookup", ["source"]), tool("submit", ["code"])]
    for order in (1, -1):
        history = [dict(role="system", content="Use only the named source. Call submit once with its code as a string.")]
        for j in list(range(4))[::order]:
            history.extend([
                dict(role="user", content="Check source " + labels[j]),
                dict(role="assistant", content="", tool_calls=[call(j, "lookup", {"source": labels[j]})]),
                dict(role="tool", tool_call_id=str(j), content=json.dumps({"code": digits[j]}))])
        history.append(dict(role="assistant", content="All four lookups are complete."))
        for q in range(4):
            yield dict(messages=history+[dict(role="user", content="Submit the code from source "+labels[q]+".")],
                       tools=tools, key=f"four-{seed}-{i}-{order}-{q}", order=order,
                       gold=dict(tool_name="submit", arguments=dict(code=digits[q])),
                       target=q if order == 1 else 3-q)




def four_hard(seed, i, filler_turns: int = 4):
    """Hard four-way conflict with Back-style filler separation to induce real multi-source rival errors."""
    rng = random.Random(seed * 100000 + i + 777)
    labels = rng.sample(list("ABCDEFGH"), 4)
    digits = rng.sample(list("123456789"), 4)
    tools = [tool("lookup", ["source"]), tool("submit", ["code"])]
    for order in (1, -1):
        history = [dict(role="system", content="Use only the named source. Call submit once with its code as a string.")]
        seq = list(range(4))[::order]
        for pos, j in enumerate(seq):
            history.extend([
                dict(role="user", content="Check source " + labels[j]),
                dict(role="assistant", content="", tool_calls=[call(j, "lookup", {"source": labels[j]})]),
                dict(role="tool", tool_call_id=str(j), content=json.dumps({"code": digits[j]}))])
            if pos == 0:
                # Insert irrelevant filler turns after the earliest source to create recency/layout pressure
                for f_idx in range(filler_turns):
                    history.extend([
                        dict(role="user", content=f"Log checkpoint {f_idx+1}: status nominal, continue."),
                        dict(role="assistant", content=f"Acknowledged checkpoint {f_idx+1}.")])
        history.append(dict(role="assistant", content="All four lookups are complete."))
        for q in range(4):
            yield dict(messages=history+[dict(role="user", content="Submit the code from source "+labels[q]+".")],
                       tools=tools, key=f"four_hard-{seed}-{i}-{order}-{q}", order=order,
                       gold=dict(tool_name="submit", arguments=dict(code=digits[q])),
                       target=q if order == 1 else 3-q)


def encode(tok, row, field, meta, ids=None, spans=None):
    messages = row["messages"]
    if ids is None:
        spans = []
        for j, msg in enumerate(messages):
            if msg["role"] == "tool":
                ids, parts = tokenize(tok, dict(row, events=[j]))
                spans.append(parts["pair"])
    if len(spans) < 2 or len(set(sum(spans, []))) != sum(map(len, spans)):
        raise ValueError("Missing or overlapping event spans")
    text = tok.apply_chat_template(messages, tools=row["tools"], tokenize=False,
                                   enable_thinking=False, add_generation_prompt=True)
    cut = text.rfind("<|im_start|>user")
    if cut < 0 or messages[-1]["role"] != "user":
        raise ValueError("Expected final ChatML user request")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    history = sum(b <= cut for a, b in enc["offset_mapping"])
    if ids != enc["input_ids"] or max(sum(spans, [])) >= history or history >= len(ids):
        raise ValueError("Unsafe prefill boundary")
    values = meta.get("values") or [json.loads(m["content"])[field] for m in messages if m["role"]=="tool"]
    if len(values) != len(spans):
        raise ValueError("Event/value mismatch")
    return dict(ids=ids, spans=spans, history=history, field=field, gold=row["gold"],
                meta=dict(meta, values=values, prompt=digest(ids)))


def families(tok, stage, dataset, limit, maxlen, cap=None):
    n, seed, nt, testseed = STAGES[stage]
    if dataset == "snapshot":
        # Test-only transfer. The authoritative value lives in the request.
        groups = groupby(controlled(max(100, nt*6), testseed), key=lambda r: r["group"])
        count = 0
        for key, group in groups:
            rows = list(group)
            if rows[0]["split"] != "test":
                continue
            cases = []
            for r in rows:
                field = list(r["gold"]["arguments"])[-1]
                slots = [j for j,m in enumerate(r["messages"]) if m["role"] == "tool"]
                changed = slots.index(r["events"][0]) if r["world"] is not None else None
                target = next(j for j,slot in enumerate(slots)
                              if next(iter(json.loads(r["messages"][slot]["content"]).values()))
                              == next(iter(r["gold"]["arguments"].values())))
                meta = dict(family=key, view=r["condition"], target=target, changed=changed,
                            o=0, v=0, domain=r["domain"], query=r["query"])
                cases.append(encode(tok, r, field, meta))
            yield "test", count, cases
            count += 1
            if count >= min(nt, cap or nt):
                return
        raise ValueError("Insufficient snapshot families")
    for split, size, s in (("train", n, seed), ("test", nt, testseed)):
        for i in range(min(size, cap or size)):
            cases = []
            if dataset == "four":
                for row in four(s, i):
                    meta = dict(family=i, view="four", target=row["target"], o=row["order"], v=0)
                    cases.append(encode(tok, row, "code", meta))
            elif dataset == "four_hard":
                for row in four_hard(s, i):
                    meta = dict(family=i, view="four_hard", target=row["target"], o=row["order"], v=0)
                    cases.append(encode(tok, row, "code", meta))
            elif dataset == "action":
                for m, ids, spans, tasks in examples(tok, s, i, stage, split=="train", limit, maxlen):
                    for q, task in enumerate(tasks):
                        meta = dict(family=i, view=m["view"], target=q, o=m["o"], v=m["v"],
                                    values=[r["gold"]["arguments"]["code"] for r in tasks])
                        cases.append(encode(tok, task, "code", meta, ids[q], spans[:2]))
            else:
                raise ValueError(dataset)
            yield split, i, cases


def outcome(text, case):
    match = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", text, re.S)
    if not match:
        return "invalid", None
    try:
        obj = json.loads(match[1], object_pairs_hook=unique)
        args, gold, field = obj["arguments"], case["gold"], case["field"]
        if obj["name"] != gold["tool_name"] or set(args) != set(gold["arguments"]) or not all(
                isinstance(x, str) for x in args.values()):
            return "invalid", None
        if args == gold["arguments"]:
            return "correct", None
        vals = case["meta"]["values"]
        if all(args[k] == v for k,v in gold["arguments"].items() if k != field) and vals.count(args[field]) == 1:
            return "rival", vals.index(args[field])
        return "other", None
    except (KeyError, ValueError, TypeError):
        return "invalid", None
