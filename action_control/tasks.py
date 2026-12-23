"""Counterbalanced conflict, matched agreement and held-out two-argument calls."""

from copy import deepcopy
from itertools import product
import json
import re

from explore import LAB  # noqa: F401  (register the repository's shared task code)
from design import digest
from explorations.design_pairs import family
from pollution_design import encode, rearrange, receipt, set_digit


# The model-specific learner never sees a test family, including at preprocessing time.
# train n/seed, test n/seed. No pilot weights reused in validation.
STAGES = {
    "smoke": (1, 2578101, 1, 2578102),
    "pilot": (96, 2578103, 64, 2578104),
    "validate": (256, 2578105, 192, 2578106),
}
VIEWS = ("wide", "back", "clean0", "clean1", "join")


def cells(stage):
    return [(1, 1)] if stage == "smoke" else list(product((1, -1), repeat=2))


def variant(task, view, flag_side):
    t = deepcopy(task)
    if view != "wide":
        rearrange(t, "back")
    targets = sorted([t["trusted"], t["events"][0]])
    if view.startswith("clean"):
        # Same clean history for the two queries. Only the indicated side is
        # compared with conflict when measuring induced errors.
        side = int(view[-1])
        set_digit(t, targets[1 - side], receipt(t, targets[side])["code"])
    args = t["gold"]["arguments"]
    args["code"] = receipt(t, t["trusted"])["code"]
    t["foil"] = receipt(t, t["events"][0])["code"]
    if view == "join":
        other = sorted([t["trusted_other"], t["matched"]])
        ref = receipt(t, other[flag_side])
        args["flag"] = ref["code"]
        system = (
            "Submit exactly one submit call with three string arguments. For code, "
            "use the selector and the requested item. For flag, use the independent "
            "source and item specified separately. Copy the respective lookup codes. "
            "Record order never determines authority. Set mark to 0."
        )
        t["messages"][0]["content"] = system
        t["tools"][-1]["function"]["description"] = (
            "Submit code and flag from the two requested records. mark is 0."
        )
        t["messages"][-1]["content"] += (
            f' For flag only, copy the code of item {ref["item"]} from source {ref["source"]}.'
        )
    return t


def examples(tok, seed, i, stage, train, limit, maxlen):
    raw = {}
    for m, t in family("layout", seed, i, 6):
        # Keep target item, join source and declaration order on different bits.
        if m["d"] == 0 and m["alt"] == (i // 4) % 2 and m["slot"] == 1:
            raw[m["v"], m["o"], m["q"]] = t
    for v, o in cells(stage):
        pair = (raw[v, o, o], raw[v, o, -o])
        previous = None
        for view in (VIEWS[:2] if train else VIEWS):
            cases = [variant(t, view, (i // 2) % 2) for t in pair]
            (a, e), (b, f) = [encode(tok, t, "native") for t in cases]
            changes = [j for j, (x, y) in enumerate(zip(a, b)) if x != y]
            if len(a) != len(b) or len(changes) != 1 or len(a) + limit > maxlen:
                raise ValueError("Expected a single selector and usable context length")
            cut = changes[0]
            if not (e == [f[1], f[0], f[3], f[2]] and max(map(max, e)) < cut
                    and min(e[0]) < min(e[1])):
                raise ValueError("Unaligned history events")
            gold = [t["gold"]["arguments"] for t in cases]
            if gold[0]["flag"] != gold[1]["flag"] or (view == "join" and
                    gold[0]["flag"] in ("0", gold[0]["code"], gold[1]["code"])):
                raise ValueError("Independent argument changed or is ambiguous")
            if (gold[0]["code"] == gold[1]["code"]) != view.startswith("clean"):
                raise ValueError("Unexpected conflict")
            if view == "back":
                previous = a, b, e, gold
            if view.startswith("clean"):
                s = int(view[-1])
                if previous[3][s] != gold[s] or e != previous[2]:
                    raise ValueError("Changed clean target or positions")
                for x, y in zip((a, b), previous[:2]):
                    diff = [j for j, (u, w) in enumerate(zip(x, y)) if u != w]
                    if len(diff) != 1 or diff[0] not in e[1 - s] or len(x) != len(y):
                        raise ValueError("Only a competing receipt may change")
            meta = dict(family=i, seed=seed, v=v, o=o, view=view,
                        history=digest(cases[0]["messages"][:-1]),
                        schema=cases[0]["schema_first"], source=cases[0]["authority"],
                        item=digest([t["messages"][-1]["content"] for t in cases]),
                        offsets=[min(x) for x in e], length=len(a), cut=cut,
                        prompts=[digest(a), digest(b)], gold=gold)
            yield meta, (a, b), e, cases


def unique(items):
    result = dict(items)
    if len(items) != len(result):
        raise ValueError("duplicate key")
    return result


def judge(text, gold, rival):
    """Score a single native submit call, including the protected fields."""
    match = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", text, re.S)
    try:
        obj = json.loads(match[1], object_pairs_hook=unique) if match else None
        args = obj["arguments"]
        valid = (obj["name"] == "submit" and set(args) == set(gold)
                 and all(type(x) is str and len(x) == 1 for x in args.values()))
    except (KeyError, TypeError, ValueError, AttributeError):
        valid = False
    status = "invalid"
    if valid:
        if args == gold:
            status = "correct"
        elif args["code"] == rival and rival != gold["code"] and all(
                args[k] == gold[k] for k in ("flag", "mark")):
            status = "rival"
        else:
            status = "other"
    return dict(choice=status, value=args["code"] if valid else None,
                flag=bool(valid and args["flag"] == gold["flag"]),
                mark=bool(valid and args["mark"] == gold["mark"]),
                code=bool(valid and args["code"] == gold["code"]))
