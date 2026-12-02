#!/usr/bin/env python3
"""Download and verify the pinned public COSMIC Parquet release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import shutil
from pathlib import Path
import subprocess

import pyarrow.parquet as pq

REPO = "mair-lab/Cosmic"
REV = "68d17ec082348e10bbd667bf00f7086723219ee8"
TASKS = ("anchor_recognition", "cognitive_mapping", "global_counting", "relative_direction", "relative_distance")


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--output", type=Path, default=Path("datasets/cosmic"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--from-staging", type=Path, help="Install already downloaded files after checking their published hashes.")
    a = p.parse_args()
    endpoint = a.endpoint.rstrip("/")
    curl = ["curl", "-fLsS", "--connect-timeout", "12", "--retry", "3", "--retry-delay", "2"]
    metadata = json.loads(subprocess.check_output(
        [*curl, "--max-time", "45", f"{endpoint}/api/datasets/{REPO}/revision/{REV}?blobs=true"]))
    if metadata["sha"] != REV:
        raise ValueError("Release revision mismatch")
    index = {entry["rfilename"]: entry for entry in metadata["siblings"]}
    work = a.work / "downloads"
    work.mkdir(parents=True, exist_ok=True)

    def fetch(task):
        name = f"{task}/test-00000.parquet"
        expected = index[name]
        oid = expected["lfs"]["sha256"]
        size = expected["size"]
        dst = a.output / name
        partial = a.from_staging / name if a.from_staging else work / (task + ".parquet.part")
        def valid(path):
            return path.exists() and path.stat().st_size == size and checksum(path) == oid
        if not valid(dst):
            if not valid(partial):
                if a.from_staging:
                    raise ValueError(f"Missing or invalid staged file: {partial}")
                subprocess.run([*curl, "--speed-limit", "1024", "--speed-time", "50", "-C", "-",
                                "-o", str(partial), f"{endpoint}/datasets/{REPO}/resolve/{REV}/{name}"], check=True)
                if not valid(partial):
                    raise ValueError(f"Checksum or size mismatch: {partial}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Copy across mounts, then rename within the data filesystem.
            staging = dst.with_suffix(".install")
            shutil.copyfile(partial, staging)
            staging.replace(dst)
            partial.unlink()
        file = pq.ParquetFile(dst)
        result = dict(path=name, sha256=oid, size=size, rows=file.metadata.num_rows,
                      columns=file.schema_arrow.names)
        print(f"{task}: {result['rows']} rows, {size} bytes, SHA-256 verified", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        manifest = list(pool.map(fetch, TASKS))
    if sum(f["rows"] for f in manifest) != 1250:
        raise ValueError("Unexpected official row count")
    (a.output / "sources.json").write_text(json.dumps(
        dict(repo=REPO, revision=REV, endpoint=endpoint, gated=metadata.get("gated"),
             private=metadata.get("private"), dataset_license=(metadata.get("cardData") or {}).get("license"),
             files=manifest), indent=2) + "\n")


if __name__ == "__main__":
    main()
