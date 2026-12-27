"""Pre-outcome construction. Only JSON whitespace changes in the synthetic stress test."""

from __future__ import annotations

from copy import deepcopy
import json
from ..agentflow_traj.data_native import align_decision_turn, render_native_spans
from ..c8_d5.cohort import family, prepare, oracle
from ..c8_d5.detector import build_sweetspot_view
from ..e56.sources import stable
from .repair import calls, length_group

FORMATS = ("equal", "insert_long", "original_long")


class Unsupported(ValueError):
    pass


def natural_stratum(row, cache):
    msgs, events = align_decision_turn(row["polluted_context"])
    hist = calls(msgs, events, cache["polluted"]["raw_lengths"])
    truth = {events[i] for i in cache["positive"]}
    return length_group(hist, truth)


def extra_cases(rows, excluded, used, cache):
    """One additional natural, hard variant per nonpilot source at most."""
    best = {}
    for i, row in enumerate(rows):
        uid, fam = row["id"], family("cp", row)
        if uid in used or fam in excluded or uid not in cache:
            continue
        group = natural_stratum(row, cache[uid])
        if not (group.get("near") or group["group"] == "shorter"):
            continue
        key = (
            group["group"] != "shorter",
            not group["same_tool"],
            stable([17043, uid]),
        )
        if fam not in best or key < best[fam][0]:
            best[fam] = (key, i)
    return [best[k][1] for k in sorted(best)]


def _value(msg):
    return msg["tool_calls"][0]["function"]["arguments"]


def _json_no_duplicates(s):
    def unique(items):
        if len(dict(items)) != len(items):
            raise Unsupported("duplicate argument keys")
        return dict(items)

    try:
        value = json.loads(s, object_pairs_hook=unique)
        if not isinstance(value, dict):
            raise Unsupported("non-object arguments")
        return stable(value)
    except json.JSONDecodeError as exc:
        raise Unsupported("non-JSON arguments") from exc


def pad(tok, raw, delta):
    """Keep original spelling. Insert whitespace before the object's closing brace."""
    if not isinstance(raw, str) or not raw.rstrip().endswith("}"):
        raise Unsupported("non-string arguments")
    digest = _json_no_duplicates(raw)
    if delta < 0 or delta > 192:
        raise Unsupported("padding outside budget")
    if not delta:
        return raw
    split = raw.rfind("}")
    options = []
    for n in range(max(1, delta - 5), delta + 6):
        for unit in (" \t", "\n "):
            amount = n if unit == " \t" else n * 2
            options.append(raw[:split] + unit * amount + raw[split:])
    # Measure in the actual call suffix. The full render is checked again below.
    ids = tok(
        [s + "}\n</tool_call>" for s in [raw] + options], add_special_tokens=False
    )["input_ids"]
    for text, ids1 in zip(options, ids[1:]):
        if len(ids1) - len(ids[0]) == delta:
            if _json_no_duplicates(text) != digest:
                raise RuntimeError("Changed argument semantics")
            return text
    raise Unsupported("cannot reach target token length")


def reformat(row, tok):
    """A balanced crossover for exactly one insertion and at least one ordinary call.

    The reference span is used only to construct the test. No annotation is passed
    to either score function. Every arm evaluates all historical units.
    """
    raw = row["polluted_context"]
    tools = row["current_tools"]
    ms, ev = align_decision_turn(raw)
    _, spans = render_native_spans(tok, ms, tools, max_length=0)
    lengths = [spans[j][1] - spans[j][0] for j in ev]
    hist = calls(raw, ev, lengths)
    rp = row["source_span"]["rule_params"]
    lo, count = rp["insert_idx"], rp["injection_len"]
    if raw[:lo] + raw[lo + count :] != row["original_context"]:
        raise ValueError("Bad original pair")
    if count != 2 or lo not in hist or len(hist) < 2 or raw[lo + 1]["role"] != "tool":
        raise Unsupported("need single inserted call and original competitor")
    old = min(
        (j for j in hist if j != lo),
        key=lambda j: (
            hist[j]["tool"] != hist[lo]["tool"],
            abs(hist[j]["tokens"] - hist[lo]["tokens"]),
            j,
        ),
    )
    base = max(v["tokens"] for v in hist.values()) + 4
    variants = {}
    sizes = []
    for name, (a, b) in zip(FORMATS, [(8, 8), (16, 0), (0, 16)]):
        row1 = dict(row)
        changed = deepcopy(raw)
        target = {lo: base + a, old: base + b}
        for i in (lo, old):
            changed[i]["tool_calls"][0]["function"]["arguments"] = pad(
                tok, _value(raw[i]), target[i] - hist[i]["tokens"]
            )
        row1["polluted_context"] = changed
        row1["original_context"] = changed[:lo] + changed[lo + count :]
        inputs = {}
        for side, field in (
            ("clean", "original_context"),
            ("polluted", "polluted_context"),
        ):
            msgs, ix = align_decision_turn(row1[field])
            tokens, bounds = render_native_spans(tok, msgs, tools, max_length=0)
            if len(tokens) > 8192 or not tokens:
                raise Unsupported("token budget")
            prompt = prepare(tok, "cp", row1, side, None)
            if prompt.tokens != tokens:
                raise Unsupported("native and generation tokens differ")
            prompt.token_match = True
            prompt.boundary_changes = sum(prompt.bounds[i] != bounds[i] for i in ix)
            lens = [bounds[i][1] - bounds[i][0] for i in ix]
            if side == "polluted":
                if any(
                    lens[ev.index(i)] != target.get(i, lengths[ev.index(i)]) for i in ev
                ):
                    raise Unsupported("rendered length mismatch")
                sizes.append(len(tokens))
            inputs[side] = (prompt, lens)
        start, end, positive = oracle(row1, inputs["polluted"][0])
        ids = inputs["polluted"][0].tokens
        if ids[:start] + ids[end:] != inputs["clean"][0].tokens:
            raise Unsupported("deletion mismatch")
        variants[name] = (
            row1,
            inputs,
            positive,
            dict(
                insert=lo,
                rival=old,
                inserted_tokens=target[lo],
                rival_tokens=target[old],
                total=len(ids),
                same_tool=hist[lo]["tool"] == hist[old]["tool"],
            ),
        )
    if len(set(sizes)) != 1:
        raise Unsupported("unbalanced total tokens")
    return variants


def extract(inputs, ext, tools, fits):
    streams = {}
    for side, (prompt, lens) in inputs.items():
        msgs, ev = align_decision_turn(prompt.messages)
        raw = ext.extract_view_record(msgs, ev, tools)
        if (
            raw is None
            or list(raw["raw_lengths"]) != lens
            or raw["n_tokens"] != len(prompt.tokens)
        ):
            raise ValueError("Unexpected counterfactual alignment")
        view = build_sweetspot_view(raw, len_free=True)
        streams[side] = {k: fit.score([view])[0] for k, fit in fits.items()}
    return streams
