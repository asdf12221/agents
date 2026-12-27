"""Locate pre-token checkpoints on a native draft without gold field names."""

import json
import re

DEC = json.JSONDecoder()


def _keys(text, start):
    if text[start] != "{":
        raise ValueError("not an object")
    i = start + 1
    while True:
        i = re.compile(r"\s*").match(text, i).end()
        if text[i] == "}":
            return
        key, end = DEC.raw_decode(text, i)
        colon = re.compile(r"\s*:\s*").match(text, end)
        if not isinstance(key, str) or not key or not colon:
            raise ValueError("invalid key")
        j = colon.end()
        val, end = DEC.raw_decode(text, j)
        yield key, i + 1, j, val
        i = re.compile(r"\s*").match(text, end).end()
        if text[i] == "}":
            return
        if text[i] != ",":
            raise ValueError("invalid object")
        i += 1


def boundaries(text, cap):
    """Use only the first complete object with a tool name and argument object."""
    for opening in re.finditer(r"\{", text):
        try:
            obj, end = DEC.raw_decode(text, opening.start())
            if (
                not isinstance(obj, dict)
                or not isinstance(obj.get("name"), str)
                or not obj["name"]
            ):
                continue
            outer = list(_keys(text, opening.start()))
            if len(outer) != len(obj):
                continue
            start = next(j for k, _, j, _ in outer if k == "name") + 1
            args = next(
                j
                for k, _, j, v in outer
                if k in ("arguments", "parameters") and isinstance(v, dict)
            )
            if args <= start:
                return []
            fields = list(_keys(text, args))
            if len({k for k, *_ in fields}) != len(fields):
                return []
            markers = [("tool", start, -1)]
            for f, (_, key, j, value) in enumerate(fields[:cap]):
                markers.append(("key", key, f))
                markers.append(
                    ("value", j + int(isinstance(value, str) and bool(value)), f)
                )
            return markers
        except (ValueError, StopIteration, IndexError, RecursionError):
            continue
    return []


def checkpoints(tok, ids, cap=4):
    """Step j predicts token j from ids[:j], including when a token straddles a quote."""

    def decode(seq):
        return tok.decode(
            seq, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    text = decode(ids)
    markers = boundaries(text, cap)
    if not markers:
        return []
    # No re-tokenization: real greedy segments may not be canonical BPE.
    # At a multi-byte character some intermediate decodes may end in a
    # replacement character. Use the last verified prefix before the field.
    prefixes = [(0, 0)]
    for j in range(1, len(ids) + 1):
        part = decode(ids[:j])
        if text.startswith(part):
            prefixes.append((len(part), j))
    ret = [dict(kind="prompt", step=0, parent=None, field=-1)]
    parent = 0
    for kind, char, field in markers:
        pos = max(idx for end, idx in prefixes if end <= char)
        if pos is None or pos <= ret[-1]["step"]:
            if kind == "tool":
                return []
            if kind == "key":
                parent = None
            continue
        ref = 0 if kind == "tool" else 1 if kind == "key" else parent
        if ref is None:
            continue
        # No ground-truth value, field identity or future token enters the feature.
        ret.append(dict(kind=kind, step=pos, parent=ref, field=field))
        if kind == "key":
            parent = len(ret) - 1
    return ret
