"""Collect compact study reports only, with SHA-256 inventory. Refuse to overwrite."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def pack(out, stage, dest):
    items = {}
    for p in out.glob("*/" + stage + "-*/pairs.csv"):
        if p.parent.name.endswith("-audit"):
            continue
        files = ["pairs.csv", "summary.json"]
        if p.parent.name != stage + "-joined":
            files.append("manifest.json")
        for name in files:
            f = p.parent / name
            items[f.relative_to(out).as_posix()] = f
    for p in out.glob("comparison/" + stage + "-*/*/comparison.json"):
        items[p.relative_to(out).as_posix()] = p
    if not items or not all(f.is_file() for f in items.values()):
        raise ValueError("Missing or incomplete compact reports")
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as z:
        sums = {}
        for name, f in sorted(items.items()):
            data = f.read_bytes()
            z.writestr(name, data)
            sums[name] = hashlib.sha256(data).hexdigest()
        z.writestr("inventory.json", json.dumps(sums, indent=2))
    print(dest, len(items), "files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=["smoke", "pilot", "validate"], required=True)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    pack(a.out, a.stage, a.dest)
