"""Verify incoming OOD rows and recompute the archived v11 control metrics."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    parser.add_argument("--archive", type=Path, default=Path("results/contextpollute_v11_clean_causal_qwen8b/ood600.jsonl"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo_root / "training/eval"))
    from lib_pollute_metrics import _metrics_for_subset

    paths = {name: args.repo_root / "data" / f"{name}.jsonl" for name in ("val", "test_ood_600")}
    val, ood = (read_rows(path) for path in paths.values())
    archive = read_rows(args.archive)
    ids = [r["id"] for r in ood]
    expected = set(ids)
    actual = [r["sample_id"] for r in archive]
    if len(expected) != len(ood) or len(archive) != len(ood) or set(actual) != expected:
        raise ValueError("Control archive must have one record for every OOD sample ID")
    seeds = [{r["provenance"]["seed_id"] for r in rows} for rows in (val, ood)]
    if seeds[0] & seeds[1]:
        raise ValueError("Source trajectories overlap across splits")
    controls = {}
    for arm in ("original_vanilla", "original_d3_d5_neg4096", "polluted_vanilla", "d3_d5_neg4096"):
        m = _metrics_for_subset([r["arms"][arm]["eval"] for r in archive])
        controls[arm] = {k: m.get(k) for k in ("n", "call_n", "behavior_acc_macro", "behavior_acc_micro",
                                                "tool_name_acc_on_call", "arg_exact_match_on_correct_name")}
    report = {
        "source": "archived v11 predictions, rescored without generation",
        "sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in {**paths, "v11_archive": args.archive}.items()},
        "val_n": len(val), "ood_n": len(ood), "val_seeds": len(seeds[0]), "ood_seeds": len(seeds[1]),
        "overlapping_seeds": 0, "ood_gold_decisions": Counter(r["gold_action"]["decision"] for r in ood),
        "legacy_clean_triggered_n": sum(r["clean_n_triggered_spans"] > 0 for r in archive),
        "controls": controls,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
