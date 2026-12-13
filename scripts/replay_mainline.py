"""CPU replay for the archived v9/v10 ContextPollute scores. Run from the checkout root."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp", type=Path, default=Path("third_party/Contextpollute"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    src = Path("experiments/contextpollute_dual_gate_v3")
    sys.path.insert(0, str(src.resolve()))
    from run_contextpollute_gated_eval import load_official_metrics, parse_action_compat
    scorer = args.cp / "training/eval/lib_pollute_metrics.py"
    log = {"metrics_sha256": sha(scorer), "parser_sha256": sha(src/"run_contextpollute_gated_eval.py"),
           "splits": {}, "groups": {}}
    metrics = load_official_metrics(args.cp)
    results = Path("results")
    for split, file in [("val", "val1121"), ("test_ood_600", "ood600")]:
        data = args.cp / "data" / (split + ".jsonl")
        rows = read(data)
        # Export only alignment keys and strata, never messages, answers or tool arguments.
        log["splits"][split] = {"sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                                 "sha256_lf": sha(data), "rows": [
            [r["id"], r["provenance"]["seed_id"], r["gold_action"]["decision"]] for r in rows]}
        paths = list(results.glob(f"contextpollute_v9_d3_rope_*/{file}_v9.jsonl"))
        if split == "test_ood_600":
            paths.extend(results.glob("contextpollute_v10_aligned_*/ood600_v10_aligned.jsonl"))
        if len(paths) != (5 if split == "val" else 9):
            raise ValueError(f"Missing archives for {split}")
        for path in sorted(paths):
            archive = read(path)
            v10 = "v10_aligned_" in str(path)
            if len(archive) != len(rows):
                raise ValueError(f"Unexpected record count in {path}")
            if v10:
                # Original v10 stored shard-local ordinals (0..149) four times.
                # Confirm the archived order against the 4 server shards if available.
                parts = [path.with_name(f"{path.stem}_shard{i}.jsonl") for i in range(4)]
                if any(p.exists() for p in parts) and archive != [r for p in parts for r in read(p)]:
                    raise ValueError(f"Shard concatenation mismatch in {path}")
            counts = Counter()
            failures = Counter()
            for pos, pred in enumerate(archive):
                idx = (pos % 150) * 4 + pos // 150 if v10 else pred["orig_idx"]
                for name, arm in pred["arms"].items():
                    parsed = parse_action_compat(metrics, arm["raw"])
                    marks = metrics.evaluate_sample(rows[idx], parsed)
                    counts[name] += 1
                    for k in ("decision_correct", "tool_name_correct", "arg_exact_match",
                              "behavior_correct", "ocr_applicable", "dpr_hit", "drr_hit"):
                        if marks[k] != arm["eval"][k]:
                            failures[k] += 1
            log["groups"][path.as_posix()] = {"sha256": sha(path), "arm_counts": dict(counts),
                                            "mismatches": dict(failures)}
            print(path, sum(counts.values()), dict(failures), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(log, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if any(x["mismatches"] for x in log["groups"].values()):
        raise SystemExit("Scoring differences detected")


if __name__ == "__main__":
    main()
