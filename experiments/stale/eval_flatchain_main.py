"""Run from the repository root with python -m experiments.stale.eval_flatchain_main."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.stale.flatchain_main import locate
from experiments.stale.lab_ultrametric_v3 import compute_ultrametric_features
from experiments.stale.probe_unified_lag_flat import load_cache


def evaluate(root, reference=None):
    rows = []
    seen = set()
    for model in ("llama32_3b", "qwen3_4b"):
        cache = root / ("cache4r_statemem_a_" + model)
        for row in load_cache(cache):
            key = (model, str(row["id"]))
            if key in seen:
                raise ValueError(f"duplicate record {key}")
            seen.add(key)
            turns = locate(compute_ultrametric_features(row), row["Z_turn"])
            if reference is not None and turns != reference[key]:
                raise ValueError(f"prediction changed for {key}")
            sessions = row["orig_block_ids"]
            gold = set(row["event_sessions"])
            if set(sessions) != set(range(18)) or not gold or not gold <= set(sessions):
                raise ValueError(f"unexpected Set A labels {key}")
            pred = set(sessions[turns])
            hits = len(pred & gold)
            rows.append((model, key[1], hits / len(gold), hits / len(pred),
                         2 * hits / (len(pred) + len(gold)), gold <= pred,
                         max(gold) in pred, len(pred - gold), 18 - len(gold), len(turns)))
    ids = [{r[1] for r in rows if r[0] == m} for m in ("llama32_3b", "qwen3_4b")]
    if ids[0] != ids[1] or len(ids[0]) != 190:
        raise ValueError("expected both models on the same 190 scenarios")
    for model in ("llama32_3b", "qwen3_4b", "all"):
        a = np.array([r[2:] for r in rows if model in ("all", r[0])])
        print(model, "n", len(a), "recall precision F1 full latest (%)",
              *np.round(a[:, :5].mean(0) * 100, 2), "FP / negatives",
              int(a[:, 5].sum()), int(a[:, 6].sum()), "FPR (%)",
              round(100 * a[:, 5].sum() / a[:, 6].sum(), 2),
              "mean turns", round(a[:, 7].mean(), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, default=Path("outputs/stale/cache_4regime"))
    parser.add_argument("--reference", type=Path, help="Optional original verified.jsonl")
    args = parser.parse_args()
    ref = None
    if args.reference:
        entries = map(json.loads, args.reference.read_text(encoding="utf8").splitlines())
        ref = {(r["model"], r["id"]): sorted(r["pred"]["main"]["turns"]) for r in entries}
    evaluate(args.cache_root, ref)
