"""Evaluation only. Match a wrong key/value to past same-tool calls, not replies."""

import json
import re


def call(text):
    # Require exactly one recognizable JSON tool call. Do not guess from code.
    found = []
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = json.JSONDecoder().raw_decode(text, m.start())
        except (ValueError, RecursionError):
            continue
        args = obj.get("arguments", obj.get("parameters"))
        if isinstance(obj.get("name"), str) and isinstance(args, dict):
            found.append((obj["name"], args))
    return found[0] if len(found) == 1 else None


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def echo(ref, positive, turns, text):
    gold = ref["gold_action"]
    parsed = call(text)
    target = gold.get("arguments")
    if not parsed or parsed[0] != gold.get("tool_name") or not isinstance(target, dict):
        return {"supported": False, "matches": []}
    name, actual = parsed
    history = []
    for i, msg in enumerate(ref["polluted_context"]):
        for tool in msg.get("tool_calls") or []:
            fn = tool.get("function") or {}
            if fn.get("name") != name:
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (ValueError, RecursionError):
                    continue
            if isinstance(args, dict):
                history.append((i, args))
    found = []
    for field, (key, value) in enumerate(actual.items()):
        if key in target and same(value, target[key]):
            continue
        kind = "value" if key in target else "key"
        msgs = {
            i
            for i, args in history
            if key in args and (kind == "key" or same(value, args[key]))
        }
        if not msgs or msgs - set(positive):
            continue
        sources = [i for i, u in enumerate(turns) if msgs.intersection(u)]
        if sources:
            found.append(dict(kind=kind, field=field, sources=sources))
    return dict(supported=True, matches=found)


def echo_report(rows, methods):
    failed = [
        r
        for r in rows
        if r["views"]["clean"]["arms"]["vanilla"]["ok"]
        and not r["views"]["polluted"]["arms"]["vanilla"]["ok"]
    ]
    cases = [r for r in failed if r["echo"]["matches"]]
    for name in methods:
        covered = selected = repaired = stage_hits = joint_hits = 0
        for r in cases:
            side = r["views"]["polluted"]
            arm = side["arms"][name]
            u = arm["unit"]
            repaired += int(arm["ok"])
            matches = r["echo"]["matches"]
            if name not in side["ranks"]:
                continue
            covered += 1
            selected += int(any(u in m["sources"] for m in matches))
            if name in side["signals"]:
                stage = side["signals"][name]["peak_stage"][u]
                loc = side["trace"]["stages"][stage]
                matched = [
                    m
                    for m in matches
                    if m["kind"] == loc["kind"] and m["field"] == loc["field"]
                ]
                stage_hits += bool(matched)
                joint_hits += any(u in m["sources"] for m in matched)
        yield dict(
            method=name,
            induced=len(failed),
            parseable_same_tool=sum(r["echo"]["supported"] for r in failed),
            echo_cases=len(cases),
            covered=covered,
            source_hits=selected,
            field_stage_hits=stage_hits if name != "c8" else None,
            joint_hits=joint_hits if name != "c8" else None,
            recovered_including_fallback=repaired,
        )
