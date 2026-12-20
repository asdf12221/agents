"""Define treatment assignment and partition before seeing any model outputs."""

from mechanisms.keys import check, key, pairs

WINDOWS = ("near", "far")
LOCAL = tuple(
    f"{w}_{op}" for w in WINDOWS for op in ("attn", "attn_noise", "mlp", "mlp_noise", "attn_lock")
)
ROUTE = ("center", "half", "amplify", "difference", "distractor", "noise", "center_lock")
ARMS = LOCAL + ROUTE


def selected(m):
    i = m["family"]
    return m["alt"] == i % 2 and m["v"] == (1, -1)[i // 2 % 2]


def windows(p, n):
    middle = (p + n - 1) // 2
    return dict(near=range(p + 1, middle + 1), far=range(middle + 1, n), all=range(p + 1, n))


def validate(rows, i, cfg):
    check(rows, i, "track")
    if cfg["audit"]:
        return
    for a, b in pairs(rows):
        ok = a["ok"] and b["ok"] and a["pre"] == b["pre"]
        expected = set(ARMS) if ok and selected(a) and cfg["protocol"] != "legacy" else set()
        for r in (a, b):
            if ("swap" in r) != ok or (expected and not r.get("sham")):
                raise ValueError("Missing state swap or MLP control")
            if set(r["arms"]) != expected or r["semantic"] == "":
                raise ValueError(f"Missing data: {i} {key(r)}")
            if r["ok"] and r["trajectory"][-1] != r["margin"]:
                raise ValueError("Final margin mismatch")
