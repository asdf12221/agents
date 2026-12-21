"""Prespecified task splits, interventions and checkpoint invariants."""

from itertools import product
from mechanisms.keys import key
from recovery.plan import expected, primary

# discovery size, test size, discovery seed, test seed
STAGES = {
    "smoke": (1, 1, 1476100, 1476101),
    "pilot": (48, 64, 1476102, 1476103),
    "validate": (128, 192, 1476104, 1476105),
}
RANK = 4
MIN_TASKS = 20
BITS = tuple("".join(x) for x in product("01", repeat=3))
# Bits indicate corrected early attention, early MLP, late attention.
PATHS = tuple("add" + b for b in BITS) + ("lock_near", "lock_far", "center", "no_far")
BASES = ("recovery", "acquired", "raw", "random")
ADAPT = tuple(k + "_" + b for k in ("nat", "art") for b in BASES + ("orth",))
DIRECTIONS = (
    ADAPT
    + tuple(k + "_" + b for k in ("natural", "remove", "keep") for b in BASES)
    + (
        "natural_orth",
        "remove_orth",
        "keep_orth",
        "live_remove",
        "live_orth",
        "erase",
        "lock",
    )
)
SWAP = (
    tuple("route" + b for b in BITS)
    + tuple("lock" + b for b in BITS)
    + tuple("vec" + b for b in ("00", "01", "10", "11"))
    + (
        "base",
        "neg000",
        "neg111",
        "half000",
        "half111",
        "shuffle000",
        "shuffle111",
        "zeroN",
        "zeroS",
    )
)


def validate(batch, i, study, audit, basis=False):
    required = expected(i, "bridge" if study == "reversal" else "natural")
    seen = set()
    for row in batch:
        m = row["meta"]
        if (
            m["family"] != i
            or key(m) in seen
            or not primary(m)
            or len(row["signature"]) != 2
        ):
            raise ValueError("Misassigned or duplicate pair")
        seen.add(key(m))
        if audit:
            continue
        if study == "reversal":
            if set(row["cells"]) != {"N", "S"}:
                raise ValueError("Missing receiver")
            groups = [(c, set(SWAP)) for c in row["cells"].values()]
        else:
            base = row["base"]
            if len(base) != 2 or row["eligible"] != (
                all(r["ok"] for r in base) and base[0]["pre"] == base[1]["pre"]
            ):
                raise ValueError("Eligibility drift")
            wanted = (
                set(PATHS + (DIRECTIONS if basis else ())) if row["eligible"] else set()
            )
            groups = [(row["arms"], wanted)]
        for cell, names in groups:
            if set(cell) != names:
                raise ValueError("Incomplete arms")
            for name, ends in cell.items():
                if len(ends) != 2 or any(
                    "margin" not in r or ("tokens" in r) != (study == "writes")
                    for r in ends
                ):
                    raise ValueError("Missing request or incorrect endpoint: " + name)
    if seen != {k for k in required if k[1:3] == (0, 1)}:
        raise ValueError("Incomplete task grid")
