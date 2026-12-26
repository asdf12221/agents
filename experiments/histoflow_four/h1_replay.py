"""Audit an exported H1-Link scorer against predictions for every held-out view."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .cache import read_cache, load, dump
from .data import digest, read_jsonl
from .h1_detector import Detector


def replay(cache, folder, weights):
    rows, info, _ = read_cache(cache)
    meta = load(folder / "manifest.json")
    if meta["target_cache"] != digest(info) or meta["partition"] != "all" or meta["source"]:
        raise ValueError("Supply a matching in-domain run with all test histories")
    history = [r for r in rows if r["split"] == "test"]
    results = {}
    for seed in meta["seeds"]:
        file = weights / f"link-{seed}.npz"
        detector = Detector.load(file)
        if detector.meta["seed"] != seed or detector.meta["plan_sha"] != info["signature"]["plan_sha"]:
            raise ValueError("Checkpoint mismatch")
        reference = read_jsonl(folder / str(seed) / "link.jsonl")
        if len(reference) != len(history):
            raise ValueError("Number of histories changed")
        top, flags, order, max_abs = 0, 0, 0, 0.
        for row, check in zip(history, reference):
            if row["uid"] != check["uid"]:
                raise ValueError("Test rows reordered")
            for side in ("clean", "polluted"):
                # Only state and context are passed. sid reproduces the tie-breaker.
                v = {k: row[side][k] for k in ("context", "state")}
                pred = detector.predict(v, signature=info["signature"], alpha=meta["alpha"],
                                        positions=row[side + "_pos"], tie_key=row["sid"])
                old = check[side]
                top += int(pred["message_index"] == old["message_index"])
                flags += int(pred["flag"] == old["flag"])
                order += int(pred["order"] == old["order"])
                max_abs = max(max_abs, float(np.max(abs(np.array(pred["events"]) - old["events"]))))
        results[seed] = dict(views=2 * len(history), top_agree=top, alarm_agree=flags,
                             full_order_agree=order, max_abs_score_diff=max_abs,
                             sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    summary = replay(args.cache, args.scores, args.weights)
    dump(args.out, summary)
    if any(r["views"] != r["top_agree"] or r["views"] != r["alarm_agree"] for r in summary.values()):
        raise SystemExit("Single-view scoring changed a top message or alarm. Check the report.")
