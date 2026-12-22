"""Collect aligned natural and canonical calls in a single family checkpoint."""

from copy import copy
from controlprobe.design import prepare as grid, CELLS, mirror, check_twins, entry
from controlprobe.common import native, forced
from .paths import edges, fixed_run
from .window import directions, bridge, depths, window, link

STAGES = {"smoke": (1, 2377101), "pilot": (64, 2377102), "validate": (192, 2377103)}
LOCS = ("wide", "back")


def info(cfg):
    n = cfg.num_hidden_layers
    return dict(
        edges=edges(n), pulse=depths(n), dose="0.08_min_factual_norm", protocol=1
    )


def prepare(tok, a, i, limit):
    cut, data, _, _ = grid(tok, a, i, limit)
    for key in CELLS:
        wide = data[("wide", *key)]
        for loc in LOCS:
            pair = data[(loc, *key)]
            filler = [mirror(tok, r, s) for r, s in zip(wide, pair)]
            check_twins(filler, cut)
            if any(
                x[1][cut:] != y[1][cut:]
                or x[1][cut:] != z[1][cut:]
                or list(x[3]) != list(z[3])
                for x, y, z in zip(wide, pair, filler)
            ):
                raise ValueError("Unaligned layout or irrelevant donor")
            data[("rev_" + loc, *key)] = filler
    return cut, data


def append(store, d):
    for k, v in d.items():
        store.setdefault(k, []).append(v)


def evaluate(ctx, prepared, p):
    cut, data = prepared
    batch = []
    for key in CELLS:
        pairs, canon, rev, rows = {}, {}, {}, {}
        for loc in LOCS:
            ab = data[(loc, *key)]
            alt = data[("rev_" + loc, *key)]
            row, pair = native(copy(ctx), ab, cut, p)
            row["filler"] = entry(alt)["signature"]
            batch.append(row)
            rows[loc] = row
            if ctx is None:
                continue
            pairs[loc] = pair
            canon[loc] = forced(ctx, ab, cut, p)
            rev[loc] = forced(ctx, alt, cut, p)
            row.update(traces=[], natural=[], geometry=[], supported=False)
        if ctx is None:
            continue
        matched = (
            all(r["eligible"] for r in rows.values())
            and pairs["wide"][0].pre == pairs["back"][0].pre
        )
        saved = {}
        for side in (0, 1):
            for group in (canon, rev):
                for pair in group.values():
                    pair[side].position()
            contrasts = {}
            for loc, other in (LOCS, LOCS[::-1]):
                t, res = fixed_run(canon[loc][side], canon[other][side], rev[loc][side])
                rows[loc]["traces"].append(t)
                append(rows[loc]["fixed"], res)
            if not matched:
                continue
            for pair in pairs.values():
                pair[side].position()
            for loc, other in (LOCS, LOCS[::-1]):
                results, t, refs, contrasts[loc], norms = bridge(
                    pairs[loc][side], pairs[other][side], rev[loc][side]
                )
                rows[loc].setdefault("norms", []).append(norms)
                rows[loc]["natural"].append(t)
                append(rows[loc]["arms"], results)
                saved[loc, side] = refs
                saved["link", loc, side] = contrasts[loc]["mid"]
            ref = pairs["wide"][side]
            ok, geo, basis = directions(
                contrasts["wide"],
                contrasts["back"],
                ref,
                (ref.r["semantic"], "orthogonal-control"),
            )
            saved[side] = (ok, geo, basis)
        for loc, row in rows.items():
            row["matched"] = matched
            if not matched:
                continue
            row["geometry"] = [saved[s][1] for s in (0, 1)]
            row["supported"] = all(saved[s][0] for s in (0, 1))
            if row["supported"]:
                budget = 0.08 * min(
                    h
                    for r in rows.values()
                    for side_norms in r["norms"]
                    for h in side_norms
                )
                dose = saved[0][2][0].new_tensor(budget)
                for side, x in enumerate(pairs[loc]):
                    other = pairs["back" if loc == "wide" else "wide"][side]
                    append(
                        row["arms"],
                        link(x, other, saved[side][2], saved["link", loc, side]),
                    )
                    append(
                        row["arms"],
                        window(
                            x,
                            saved[loc, side],
                            saved[side][2],
                            dose,
                            row["norms"][side],
                        ),
                    )
    return batch
