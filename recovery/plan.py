"""Selection, intervention inventory and checkpoint checks, independent of model output."""

from itertools import product
from mechanisms.keys import key
from retention.plan import selected

STAGES = {"smoke": (1, 1217401), "pilot": (48, 1217402), "validate": (192, 1217403)}
# Every primary pair gets the same treatments. Only the preassigned quarter
# additionally decodes expensive secondary arms to completion.
CHANNELS = ("near", "far", "attn", "first", "last")
REMOVE = tuple(f"{op}_{site}" for site in CHANNELS for op in ("erase", "null"))
LOCK = ("near", "far", "all", "first", "last")
NATURAL = (
    REMOVE
    + ("center", "reverse", "distractor", "noise")
    + tuple("lock_" + w for w in LOCK)
    + ("only_near", "only_far")
)
FULL = {"center", "lock_near", "lock_far", "lock_all", "erase_far", "null_far", "only_far"}
FIXED = ("NF", "SF")
CELLS = ("NN", "NF", "SN", "SF")
DONORS = ("NN", "SF")
MODES = ("route", "frozen", "lock")


def primary(m):
    return m["d"] == 0 and m["slot"] == 1


def include(m, part):
    if part == "bridge":
        return primary(m) and m["alt"] == m["family"] % 2
    return primary(m) or selected(m)


def expected(i, part):
    cells = set()
    for schema, d, slot, alt, v, o in product(
        ("code", "flag"), (0, 3), (1, 2), (0, 1), (1, -1), (1, -1)
    ):
        m = dict(family=i, schema=schema, d=d, slot=slot, alt=alt, v=v, o=o, q=o, cue="none")
        if include(m, part):
            cells.add(key(m))
    return cells


def validate(batch, i, part, audit=False):
    seen = set()
    for entry in batch:
        m = entry["meta"]
        if m["family"] != i or key(m) in seen:
            raise ValueError("Repeated or misassigned task")
        seen.add(key(m))
        if audit:
            continue
        r = entry["base"]
        if len(r) != 2 or r[0]["pre"] != r[1]["pre"] and entry["eligible"]:
            raise ValueError("Unaligned requests")
        if entry["eligible"] != (all(x["ok"] for x in r) and r[0]["pre"] == r[1]["pre"]):
            raise ValueError("Eligibility drift")
        if part == "natural":
            wanted = set(NATURAL) if primary(m) and entry["eligible"] else set()
            for side in r:
                if set(side["arms"]) != wanted:
                    raise ValueError("Incomplete arm inventory")
                if wanted and not side["identity"]:
                    raise ValueError("Missing identity check")
                for arm, x in side["arms"].items():
                    if ("tokens" in x) != (arm in FULL or selected(m)):
                        raise ValueError("Wrong endpoint")
        else:
            complete = entry["eligible"]
            wanted = CELLS if complete else FIXED
            if set(entry["cells"]) != set(wanted):
                raise ValueError("Missing paired context")
            for name in wanted:
                cell = entry["cells"][name]
                arms = {"base", "local", "local_lock", "reverse", "distractor"}
                if complete:
                    arms.update(d + "_" + mode for d in DONORS for mode in MODES)
                if set(cell) != arms or any(len(v) != 2 for v in cell.values()):
                    raise ValueError("Incomplete bridge")
    if seen != expected(i, part):
        raise ValueError(f"Incomplete grid at {i}")
