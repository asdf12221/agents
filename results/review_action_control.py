"""Read compact pilot tables only. Print exact counts for ACTION_CONTROL.md."""

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ("Qwen3-8B", "Qwen3-4B", "Qwen3-1.7B", "Hermes-3-Llama-3.1-8B")


def load(model, directory, part):
    path = ROOT / directory / model / ("pilot-" + part) / "pairs.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def count(rows, *keys):
    return {k: sum(int(float(r[k])) for r in rows) for k in keys}


def layout(model):
    rows = load(model, "layoutpath", "path")
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["family"])].append(r)
    if len(rows) != 512 or set(groups) != set(range(64)) or any(
            len({(r["schema"], r["v"], r["o"]) for r in g}) != 8 for g in groups.values()):
        raise ValueError("Unexpected layout coverage")
    stuck = [g for g in groups.values() if all(int(r["B_late"]) for r in g)]
    late = [r for r in rows if all(int(r[f"fixed_{k}_candidate"])
            and float(r[f"fixed_{k}_x"]) < 0 < float(r[f"fixed_{k}_y"]) for k in "WB")]
    return dict(**count(rows, "W_actual", "B_actual", "lost", "target", "fixed_B_top",
                        "F_write3_top_into_B", "F_read3_top_into_B", "F_upto3_top_into_B",
                        "F_upto4_top_into_B"),
                response=sum(float(r["fixed_B_B"]) > 0 for r in rows),
                wide_stuck=sum(all(int(r["W_late"]) for r in g) for g in groups.values()),
                back_stuck=len(stuck),
                stuck_with_response=sum(all(float(r["fixed_B_B"]) > 0 for r in g) for g in stuck),
                stuck_with_wide_success=sum(any(int(r["W_actual"]) for r in g) for g in stuck),
                late_subset=len(late), subset=count(late, "F_upto3_top_into_B", "F_nullupto3_top_into_B"))


def writes(model):
    rows = load(model, "writepaths", "writes")
    if len(rows) != 1024 or len({r["family"] for r in rows}) != 64:
        raise ValueError("Unexpected write coverage")
    rescued = [r for r in rows if r["add000_rescue"] == "1"]
    a, b = "add110_call", "add111_call"
    # Match the original intention-to-treat convention for unavailable boundaries.
    eligible = sum(r["add000_call"] != "" for r in rows)
    for r in rows:
        if r["add000_call"] == "":
            if r[a] or r[b]:
                raise ValueError("Partially missing replay")
            r["add000_call"] = r[a] = r[b] = r["actual"]
    return dict(eligible=eligible, **count(rows, "actual", "add000_call", a, b),
                gain=sum(int(r[a]) > int(r[b]) for r in rows),
                loss=sum(int(r[a]) < int(r[b]) for r in rows),
                rescued=len(rescued), failed_full=sum(1-int(r["add111_rescue"]) for r in rescued))


def recovery(model):
    rows = [r for r in load(model, "recovery", "natural") if int(r["d"]) == 0 and int(r["slot"]) == 1]
    rescued = [r for r in rows if int(r["actual"]) == 0 and r["only_far_net"] == "1"]
    return dict(families=len({r["family"] for r in rows}), pairs=len(rows), rescued=len(rescued),
                failed_full=sum(int(r["center_net"]) == 0 for r in rescued))


if __name__ == "__main__":
    for name in MODELS:
        print(name, json.dumps(dict(layout=layout(name), writes=writes(name), recovery=recovery(name))))
