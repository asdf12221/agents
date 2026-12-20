import itertools


def key(r):
    return tuple(r[k] for k in ("schema", "d", "slot", "alt", "q", "v", "o", "cue"))


def recipient(r, i):
    # Each edit family crosses both schemas, depths, layouts and requests.
    return r["cue"] == "none" and r["v"] == (1, -1)[i // 2 % 2] and r["o"] == (1, -1)[i // 4 % 2]


def check(rows, i, part):
    expected = set()
    for schema, d, s, a, q, v, o in itertools.product(
        ("code", "flag"), (0, 3), (1, 2), (0, 1), (1, -1), (1, -1), (1, -1)
    ):
        if part == "track" or (
            a == i % 2 and v == (1, -1)[i // 2 % 2] and o == (1, -1)[i // 4 % 2]
        ):
            expected.add((schema, d, s, a, q, v, o, "none"))
    if (
        len(rows) != len(expected)
        or {key(r) for r in rows} != expected
        or len({r["semantic"] for r in rows}) != len(rows)
        or any(r["family"] != i for r in rows)
    ):
        raise ValueError(f"Missing or duplicated cells, task {i}")
    for a, b in pairs(rows):
        if (a["history"], a["gold"], a["foil"]) != (b["history"], b["foil"], b["gold"]):
            raise ValueError("Mismatched opposite requests")


def pairs(rows):
    index = {key(r): r for r in rows}
    for r in rows:
        if r["q"] * r["o"] == 1:
            yield r, index[key(dict(r, q=-r["q"]))]
