"""Recompute the archived fixed-prefix interactions from unchanged pilot cells."""

from pathlib import Path
import argparse
import json
import csv
import hashlib
import numpy as np
from layoutpath.contrasts import factorial, directions, split

ROOT = Path(__file__).resolve().parent / "results" / "controlprobe"


def recover(root):
    inv = json.loads((ROOT / "inventory.json").read_text())
    outputs = []
    for path in sorted(ROOT.glob("*/pilot-layout/pairs.csv")):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        name = path.relative_to(ROOT).as_posix()
        if inv[name] not in [
            hashlib.sha256(b).hexdigest() for b in (data, data.replace(b"\n", b"\r\n"))
        ]:
            raise ValueError("Inventory mismatch for " + name)
        cells = {}
        for row in csv.DictReader(data.decode().splitlines()):
            if row["layout"] not in ("wide", "back"):
                continue
            key = tuple(
                int(row[k]) if k != "schema" else row[k]
                for k in ("family", "schema", "o", "v")
            )
            block = cells.setdefault(key, {})
            if row["layout"] in block:
                raise ValueError("Duplicate physical cell")
            block[row["layout"]] = row
        if len(cells) != 512 or len({x[0] for x in cells}) != 64:
            raise ValueError("Pilot incomplete")
        buf = {}
        for (i, *_), block in cells.items():
            w, b = block["wide"], block["back"]
            for f in ("R", "B", "C", "pref", "top"):

                def g(x, k="base"):
                    return float(x["F_" + k + "_" + f])

                if not np.allclose(
                    [g(w, "joint"), g(b, "joint"), g(w, "history"), g(w, "suffix")],
                    [g(b), g(w), g(b, "suffix"), g(b, "history")],
                    atol=1.0e-6,
                    rtol=0,
                ):
                    raise ValueError("Crossed cells disagree")
                z = factorial(g(w), g(w, "history"), g(w, "suffix"), g(b))
                for tag in (
                    "early",
                    "key",
                    "value",
                    "late",
                    "target",
                    "other",
                    "history",
                    "suffix",
                    "content_phase",
                ):

                    def delta(x):
                        if tag == "content_phase":
                            return split(
                                g(x, "raw"), g(x, "early"), g(x, "phase"), g(x)
                            )
                        return g(x, tag) - g(x)

                    z.update(
                        {
                            tag + "_" + k: v
                            for k, v in directions(delta(w), delta(b)).items()
                        }
                    )
                for k, v in z.items():
                    buf.setdefault((f, k), np.zeros(64))[i] += v / 8
        rng = np.random.default_rng(49031)
        draws = rng.multinomial(64, np.full(64, 1 / 64), size=5000)
        for (f, k), v in sorted(buf.items()):
            low, h = np.quantile(draws @ v / 64, [0.025, 0.975])
            outputs.append(
                [
                    path.parents[1].name,
                    f,
                    k,
                    512,
                    64,
                    *[round(float(t), 7) for t in (v.mean(), low, h)],
                ]
            )
    if len({r[0] for r in outputs}) != 4:
        raise ValueError("Need four models")
    root.parent.mkdir(parents=True, exist_ok=True)
    with root.open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "endpoint",
                "contrast",
                "pairs",
                "families",
                "mean",
                "lo95",
                "hi95",
            ]
        )
        writer.writerows(outputs)
    print(root, len(outputs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/layoutpath/repaired.csv"))
    recover(p.parse_args().out)
