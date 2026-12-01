#!/usr/bin/env python3
"""Write a shareable input inventory: IDs, labels, and ordered image hashes."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path


@lru_cache(maxsize=None)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    root = args.manifest.resolve().parent
    for line in args.manifest.read_text().splitlines():
        x = json.loads(line)
        paths = [v if isinstance(v, list) else [v] for v in x["images"]]
        hashes = [[digest((root / p).resolve()) for p in group] for group in paths]
        stable_input = [x["question"], list(x["options"].items()), x.get("scene_gt")]
        rows.append(dict(id=x["id"], gold=x["answer"], category=x["category"], image_sha256=hashes,
                         prompt_fields_sha256=sha256(json.dumps(stable_input, ensure_ascii=False,
                                                               sort_keys=True).encode()).hexdigest(),
                         **{k: x[k] for k in ("timestamps_s", "shard") if k in x}))
    payload = dict(manifest_sha256=digest(args.manifest), rows=rows)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
