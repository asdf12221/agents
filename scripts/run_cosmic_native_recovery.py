#!/usr/bin/env python3
"""Run one positional slice of an existing COSMIC shard without changing its protocol."""
import argparse
import json
from pathlib import Path
import sys

import run_cosmic_crdt_v1_hf as runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original_config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--skip", type=int, required=True)
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--parts", type=int, required=True)
    a = p.parse_args()
    config = json.loads(a.original_config.read_text())
    if config["modes"] != ["nl_author_official"]:
        p.error("Only the separate author reference can be recovered in new batches")
    if not (0 <= a.skip < len(config["plan"]) and 0 <= a.part < a.parts):
        p.error("Invalid slice")
    load_subset = runner.load_official_subset

    def sliced(data, plan):
        reference = [(r["task"], r["row_index"]) for r in config["plan"]]
        if list(plan) != reference:
            raise ValueError("Original shard order mismatch")
        return load_subset(data, plan[a.skip + a.part::a.parts])

    runner.load_official_subset = sliced
    sys.argv[:] = [sys.argv[0], "--output", str(a.output), "--batch", "1"]
    for field in ("data", "model", "per_task", "seed", "shard", "shards",
                  "max_image_pixels", "nl_turns", "match_manifest"):
        sys.argv += ["--" + field.replace("_", "-"), str(config[field])]
    sys.argv += ["--modes", "nl_author_official"]
    runner.main()


if __name__ == "__main__":
    main()
