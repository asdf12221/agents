#!/usr/bin/env python3
"""Generate the zero-dependency 3D pinhole rendered multi-view benchmark with exact GT poses/landmarks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from spatial_crdt.render_gt_bench import generate_rendered_gt_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate rendered multi-view RGB benchmark with exact GT poses.")
    parser.add_argument("--output-dir", type=str, default="data/rendered_gt_bench", help="Output directory.")
    parser.add_argument("--num-scenes", type=int, default=40, help="Number of 2/3-agent scenes to render.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    jsonl_path = generate_rendered_gt_benchmark(
        output_dir=args.output_dir,
        num_scenes=args.num_scenes,
        seed=args.seed,
    )
    print(f"Generated {args.num_scenes} rendered GT multi-view scenes -> {jsonl_path}")


if __name__ == "__main__":
    main()
