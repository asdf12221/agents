"""All selectors operate on a single view. Gold spans are joined after decoding."""

from __future__ import annotations

import json
import numpy as np
import torch

from ..c8_d5.cohort import grade, family
from ..c8_d5.fork_audit import Draft
from ..c8_d5.run_thermoloop import get_atomic_candidate_turns
from ..e56.sources import stable

LEARNED = ("e0", "e0_flow", "e0_depth", "e5", "e5_depth", "e5_flow", "e5_turn", "e6")
BASELINES = ("long_call", "long_args", "long_name", "long_reply", "recent_call")
ARMS = LEARNED + BASELINES
POLICIES = ("strict", "fork")


def calls(messages, events, lengths):
    result = {}
    for j, i in enumerate(events):
        fns = messages[i].get("tool_calls") or []
        if not fns:
            continue
        if len(fns) != 1 or messages[i]["role"] != "assistant":
            raise ValueError("Expected one call per historical unit")
        f = fns[0]["function"]
        a = f["arguments"]
        if not isinstance(a, str):
            a = json.dumps(a, ensure_ascii=False)
        result[i] = dict(
            tokens=int(lengths[j]),
            args=len(a),
            name=len(f["name"]),
            tool=stable(f["name"]),
        )
    return result


def length_group(history, truth):
    """Diagnostics only. Never used by the rankers or repair policies."""
    adds = [v for i, v in history.items() if i in truth]
    old = [v for i, v in history.items() if i not in truth]
    if not adds:
        return dict(group="no_inserted_call")
    if not old:
        return dict(group="no_rival")
    a = max(x["tokens"] for x in adds)
    b = max(x["tokens"] for x in old)
    return dict(
        group="longer" if a > b else "shorter" if a < b else "tie",
        near=max(a, b) <= 1.25 * min(a, b),
        gap=a - b,
        injected=a,
        original=b,
        same_tool=any(x["tool"] == y["tool"] for x in adds for y in old),
    )


def rankers(messages, events, units, lengths, streams):
    """Each returned value is a unit index. Preserve the historical max/tie convention."""
    if not units or streams is None:
        return {k: None for k in ARMS}
    pos = {m: j for j, m in enumerate(events)}
    unit_of = {m: i for i, unit in enumerate(units) for m in unit}
    ix = [[pos[m] for m in unit] for unit in units]

    def order(values):
        return max(range(len(units)), key=lambda i: (values[i], i))

    def pool(key, field):
        score = np.asarray(streams[key][field])
        if score.shape != (len(events),) or not np.isfinite(score).all():
            raise ValueError("Scores not aligned to historical events")
        return np.asarray([max(score[j] for j in group) for group in ix])

    rank = {}
    for key in LEARNED:
        source, _, mode = key.partition("_")
        if mode == "turn":
            vals = (pool(source, "flow") + pool(source, "depth")) / 2
        else:
            vals = pool(source, mode or "fused")
        rank[key] = order(vals)
    hist = calls(messages, events, lengths)
    for name, field in (
        ("long_call", "tokens"),
        ("long_args", "args"),
        ("long_name", "name"),
    ):
        rank[name] = unit_of[max(hist, key=lambda j: hist[j][field])] if hist else None
    reply = [i for i in events if messages[i]["role"] == "tool"]
    rank["long_reply"] = (
        unit_of[max(reply, key=lambda i: lengths[pos[i]])] if reply else None
    )
    rank["recent_call"] = unit_of[max(hist)] if hist else None
    return rank


def decode(prompt, draft, lengths, streams):
    units = get_atomic_candidate_turns(prompt)
    ranks = rankers(
        prompt.messages, prompt.events, [a for a, _ in units], lengths, streams
    )
    log = {}
    arms = {"vanilla": (draft.native, False)}
    tested = {}
    for name, idx in ranks.items():
        if idx is None:
            log[name] = dict(selected=[])
            for p in POLICIES:
                arms[name + "_" + p] = (draft.native, False)
            continue
        if idx not in tested:
            msgs, span = units[idx]
            old = draft.legacy(span)
            strict = bool(old["any_flip"] and old["dH_pk"] <= 0)
            fork = draft.audit((span,))
            diag = dict(
                selected=msgs,
                flip=bool(old["any_flip"]),
                dh=float(old["dH_pk"]),
                first=fork["first"],
                mismatch=fork["mismatch"],
                dh_first=fork["dh_first"],
            )
            tested[idx] = (
                diag,
                {
                    "strict": (
                        draft.continuous((span,)) if strict else draft.native,
                        strict,
                    ),
                    "fork": (
                        draft.edit(fork) if fork["accept"] else draft.native,
                        bool(fork["accept"]),
                    ),
                },
            )
        log[name], values = tested[idx]
        for rule, outcome in values.items():
            arms[name + "_" + rule] = outcome
    return dict(
        loc=log,
        arms=arms,
        unique_units=len(tested),
        cost=dict(draft.cost),
        aligned=prompt.token_match,
        boundary_changes=prompt.boundary_changes,
    )


@torch.inference_mode()
def evaluate(item, model, tok, eos, streams, lens, metrics):
    idx, prompts, ix, ref, positive = item
    results = {}
    for side in ("polluted", "clean"):
        q = prompts[side]
        draft = Draft(model, tok, q, eos)
        results[side] = decode(q, draft, lens[side], streams[side] if streams else None)
        del draft
    for view in results.values():
        for key, (text, flag) in view["arms"].items():
            view["arms"][key] = dict(
                **grade("cp", metrics, ref, text), triggered=flag, text_sha=stable(text)
            )
    p = prompts["polluted"]
    hist = calls(p.messages, p.events, lens["polluted"])
    diag = length_group(hist, positive)
    view = results["polluted"]
    for name, loc in list(view["loc"].items()):
        view["loc"][name] = dict(loc, hit=bool(set(loc["selected"]) & set(positive)))
    return dict(
        uid=ref["id"],
        index=idx,
        family=family("cp", ref),
        matched=ix is not None,
        positive=positive,
        length=diag,
        **results,
    )
