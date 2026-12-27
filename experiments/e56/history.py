"""Normalize public sources into user-ended prefixes. Never execute calls."""

from __future__ import annotations
import hashlib
import json
import random
import re
from collections import Counter
from .sources import stable

# WeAgentAI/ContextPollute, data_generation/1_split_seeds.py (7092220).
HELD = set(
    """update_reservation_passengers get_reservation_details
return_delivered_order_items modify_pending_order_address
modify_pending_order_payment get_product_details""".split()
)
TAGS = ("inherit", "overwrite", "partial", "retry", "entity_switch")
BAD = (KeyError, ValueError, TypeError, AttributeError, IndexError)


def obj(x):
    return json.loads(x) if isinstance(x, str) else x


def content(x):
    if isinstance(x, str):
        return x
    if x is None:
        return ""
    return json.dumps(x, ensure_ascii=False, allow_nan=False)


def normalize(s):
    return " ".join(s.casefold().split())


def users(messages):
    return [normalize(m["content"]) for m in messages if m["role"] == "user"]


def schemas(row):
    out = []
    for t in obj(row["tools"]):
        f = t.get("function", t)
        if f["name"] != "think":
            out.append(
                dict(
                    type="function",
                    function=dict(
                        name=f["name"],
                        description=f.get("description") or "",
                        parameters=f.get("parameters")
                        or {"type": "object", "properties": {}},
                    ),
                )
            )
    if not out:
        raise ValueError("empty schema")
    return out


def ap_messages(r):
    if not r["system"] or not obj(r["tools"]):
        raise ValueError("incomplete APIGen")
    out = [dict(role="system", content=r["system"])]
    thinking = False
    for m in r["conversations"]:
        role = m["from"]
        v = m["value"]
        if role == "observation":
            if not thinking:
                out.append(dict(role="tool", content=v))
            thinking = False
        elif role == "function_call":
            f = obj(v)
            args = obj(f["arguments"])
            if not isinstance(args, (dict, list)):
                raise ValueError("arguments")
            thinking = f["name"] == "think"
            if not thinking:
                out.append(
                    dict(
                        role="assistant",
                        content="",
                        tool_calls=[
                            dict(function=dict(name=f["name"], arguments=args))
                        ],
                    )
                )
        else:
            thinking = False
            out.append(
                dict(role={"human": "user", "gpt": "assistant"}[role], content=v)
            )
    return out


def last_call(ms):
    for i in range(len(ms) - 1, 0, -1):
        if ms[i].get("tool_calls"):
            return i if ms[i - 1]["role"] == "user" else None
    return None


def ap_groups(data):
    """Independently implement the public seed packing as an extra exclusion.
    These reconstructed groups are not the authors' private split manifest.
    """
    groups = {}
    rest = []
    for i, row in enumerate(data):
        sid = f"apigen_{i:04d}"
        try:
            ms = ap_messages(row)
            j = last_call(ms)
            name = ms[j]["tool_calls"][0]["function"]["name"] if j else ""
        except BAD:
            name = ""
        if name in HELD:
            groups[sid] = "ood"
        else:
            rest.append(sid)
    random.Random(42).shuffle(rest)
    budget = dict(
        train=len(rest) * 0.7,
        val=len(rest) * 0.1,
        test_indist=len(rest) * (1 - 0.7 - 0.1),
    )
    n = Counter()
    for sid in rest:

        def cost(split):
            # Match the public tie break, including floating-point tie order.
            salt = hashlib.md5(("42\t" + sid + split).encode()).hexdigest()
            return (
                sum(
                    abs(n[k] + int(k == split) - v) / max(1.0, v)
                    for k, v in budget.items()
                )
                + (int(salt, 16) % 1000) * 1e-12
            )

        winner = min(budget, key=cost)
        groups[sid] = winner
        n[winner] += 1
    return groups


def exclusions(paths, ap, groups):
    sids = set()
    exact = set()
    starts = set()
    report = {}
    for name, path in paths.items():
        seen = set()
        count = 0
        with path.open(encoding="utf8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                sid = r["provenance"]["seed_id"]
                if sid not in groups:
                    raise ValueError("unrecognized CP seed " + sid)
                u = users(r["original_context"])
                raw = [
                    normalize(m["value"])
                    for m in ap[int(sid.split("_")[1])]["conversations"]
                    if m["from"] == "human"
                ]
                if not u or u != raw[: len(u)]:
                    raise ValueError("CP/APIGen index drift: " + sid)
                exact.add(stable(u))
                if len(u[0]) >= 40:
                    starts.add(u[0])
                seen.add(sid)
                count += 1
        if not count or sids & seen:
            raise ValueError("missing or overlapping CP partitions")
        report[name] = dict(
            rows=count,
            families=len(seen),
            reconstructed=Counter(groups[i] for i in seen),
        )
        sids.update(seen)
    return sids, exact, starts, report


def failed(response):
    try:
        v = obj(response)
    except ValueError:
        return bool(
            re.match(
                r"(?i)^\s*(?:error|exception|failed|invalid|not found)\b", response
            )
        )
    return isinstance(v, dict) and bool(
        v.get("error")
        or v.get("errors")
        or v.get("success") is False
        or str(v.get("status", "")).lower()
        in {"error", "failed", "failure", "invalid", "not_found"}
    )


def behavior(past, name, args):
    """Weak, mutually exclusive sampling tags. No claim about user intent."""
    for prev, old, reply in reversed(past):
        if prev != name:
            continue
        if failed(reply):
            return "retry"
        keys = {
            k
            for k in old.keys() & args.keys()
            if old[k] is not None and args[k] is not None
        }
        diff = {k for k in keys if stable(old[k]) != stable(args[k])}
        if any(
            re.search(
                r"(?i)(?:^id$|_id$|Id$|_uuid$|_number$|_email$|^email$|^username$|^account$|_address$)",
                k,
            )
            for k in diff
        ):
            return "entity_switch"
        if diff and keys - diff:
            return "partial"
        if diff:
            return "overwrite"
        if keys:
            return "inherit"
        break
    return "other"


def prefix(ms, cut, valid):
    """Keep complete single-call pairs only. Never infer order of parallel replies."""
    out = []
    past = []
    pending = None
    for m in ms[:cut]:
        role = m["role"]
        if role not in {"assistant", "system", "user", "tool"} or (
            role == "system" and out
        ):
            raise ValueError("role")
        msg = dict(role=role, content=content(m.get("content")))
        if (pending is not None) != (role == "tool"):
            raise ValueError("unpaired tool")
        if role == "tool":
            src, token, name, args = pending
            if m.get("tool_call_id") and src != m["tool_call_id"]:
                raise ValueError("wrong tool id")
            if m.get("name") and m["name"] != name:
                raise ValueError("wrong tool name")
            msg["tool_call_id"] = token
            past.append((name, args, msg["content"]))
            pending = None
        elif m.get("tool_calls"):
            if role != "assistant" or len(m["tool_calls"]) != 1:
                raise ValueError("parallel or malformed call")
            call = m["tool_calls"][0]
            f = call["function"]
            name = f["name"]
            args = obj(f["arguments"])
            if name not in valid or not isinstance(args, dict):
                raise ValueError("invalid arguments/schema")
            token = "call_" + stable([len(out), name, args])[:12]
            pending = (call.get("id"), token, name, args)
            msg["tool_calls"] = [
                dict(
                    type="function",
                    id=token,
                    function=dict(name=name, arguments=content(args)),
                )
            ]
        if role != "system" or msg["content"].strip():
            out.append(msg)
    if (
        pending
        or not past
        or out[-1]["role"] != "user"
        or not out[-1]["content"].strip()
        or len(users(out)) < 2
    ):
        raise ValueError("no complete history")
    return out, past


def example(row, sid, ap=False):
    ms = ap_messages(row) if ap else obj(row["messages"])
    tools = schemas(row)
    valid = {t["function"]["name"] for t in tools}
    if ap:
        j = last_call(ms)
        cuts = [j] if j else []
    else:
        cuts = [
            i
            for i in range(len(ms) - 1, 0, -1)
            if ms[i - 1]["role"] == "user" and ms[i].get("tool_calls")
        ]
    for i in cuts:
        m = ms[i]
        if m["role"] != "assistant" or len(m["tool_calls"]) != 1:
            continue
        target = m["tool_calls"][0]["function"]
        name = target["name"]
        args = obj(target["arguments"])
        if name in HELD or name not in valid or not isinstance(args, dict):
            continue
        try:
            msgs, past = prefix(ms, i, valid)
        except ValueError:
            continue
        if len(content(msgs)) + len(content(tools)) > 44000:
            continue
        # Only the sampling tag survives. No future messages / target in the prompt.
        return dict(
            sid=sid,
            source="ap" if ap else "nv",
            tag=behavior(past, name, args),
            messages=msgs,
            tools=tools,
        )
    return None
