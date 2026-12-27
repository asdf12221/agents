"""Pinned public sources. No remote dataset code, credentials or tool execution."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

NV = (
    "nvidia/Nemotron-Agentic-v1",
    "ea36074628ef1a48692015d15980d3b9525d0b46",
    "data/tool_calling.jsonl",
    5338348607,
    "f537a901d38a999627b8fe59e77a1007af0d79d71a892ad9a4a3d80456e5601b",
)
AP = (
    "Salesforce/APIGen-MT-5k",
    "abc4a517d67c541f85f6470cbd8fd3186b36830e",
    "apigen-mt_5k.json",
    127761256,
    "5225b54198c1d4d2ae9ff14ddd98341751677138efe64ded10dcb770276b5841",
)
WINDOWS = 64
WIDTH = 24 * 1024**2
FILES_SHA = "621eb00c913652fbae8c39cb7176e8d4f05d26b7dd4d39f0538581885eada4f6"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def stable(x):
    return hashlib.sha256(
        json.dumps(
            x,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temp, path)


def read(path):
    return json.loads(path.read_bytes())


def blocks():
    # Same offsets across all machines, independent of download order.
    for i in range(WINDOWS):
        start = i * NV[3] // WINDOWS - WIDTH // 2 if i else 0
        yield start, start + WIDTH - 1


def fetch_block(src, start, end, path, local=None):
    repo, rev, file, total, _ = src
    check = path.with_suffix(".sha256")
    size = end - start + 1
    if (
        path.is_file()
        and path.stat().st_size == size
        and check.exists()
        and sha(path) == check.read_text().strip()
    ):
        return path
    temp = path.with_suffix(".partial")
    for trial in range(5):
        try:
            if local:
                with local.open("rb") as f:
                    f.seek(start)
                    buf = f.read(size)
            else:
                url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}"
                req = urllib.request.Request(
                    url,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "User-Agent": "HistoFlowData/1.0",
                        "Accept-Encoding": "identity",
                    },
                )
                with urllib.request.urlopen(req, timeout=100) as r:
                    if (
                        r.status != 206
                        or r.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{total}"
                    ):
                        raise ValueError(
                            f"{repo} server ignored byte range, pass the pinned local file"
                        )
                    buf = r.read(size)
            if len(buf) != size:
                raise ValueError(f"incomplete {repo} block {start}")
            temp.write_bytes(buf)
            os.replace(temp, path)
            check.write_text(sha(path) + "\n")
            return path
        except (OSError, ValueError):
            if trial == 4:
                raise
            time.sleep(2**trial)
    raise RuntimeError("download failed")


def parts(root):
    return [root / f"nv_{start}.part" for start, end in blocks()]


def validate(root):
    files = [root / AP[2], *parts(root)]
    manifest = read(root / "sources.json")
    if (
        manifest["revisions"] != [NV[1], AP[1]]
        or len(manifest["files"]) != len(files)
        or stable(manifest["files"]) != FILES_SHA
    ):
        raise ValueError("different source revisions")
    for p in files:
        if sha(p) != manifest["files"][p.name]:
            raise ValueError(f"source changed: {p}")
    if manifest["files"][AP[2]] != AP[4]:
        raise ValueError("APIGen checksum failed")
    return manifest


def nv_rows(root):
    for part in parts(root):
        with part.open("rb") as f:
            if part.name != "nv_0.part":
                next(f, None)  # discard the leading fragment, even at an exact boundary
            for line in f:
                if line.endswith(b"\n") and line.strip():
                    yield json.loads(line)


def prepare(root, workers=4, nemotron=None, apigen=None):
    root.mkdir(exist_ok=True, parents=True)
    for src, p in ((NV, nemotron), (AP, apigen)):
        if p and sha(p) != src[4]:
            raise ValueError(f"expected pinned full file for {src[0]}")
    dst = root / AP[2]
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        if not dst.exists() or sha(dst) != AP[4]:
            ap = [
                pool.submit(
                    fetch_block,
                    AP,
                    s,
                    min(AP[3], s + WIDTH) - 1,
                    root / f"ap_{s}.part",
                    apigen,
                )
                for s in range(0, AP[3], WIDTH)
            ]
            tmp = dst.with_suffix(".partial")
            with tmp.open("wb") as f:
                for job in ap:
                    f.write(job.result().read_bytes())
            if sha(tmp) != AP[4]:
                raise ValueError("APIGen checksum mismatch. Check AP block files.")
            os.replace(tmp, dst)
            for job in ap:
                p = job.result()
                p.unlink()
                p.with_suffix(".sha256").unlink()
        print("APIGen verified", flush=True)
        jobs = [
            pool.submit(fetch_block, NV, s, e, p, nemotron)
            for (s, e), p in zip(blocks(), parts(root))
        ]
        for i, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            job.result()
            print(f"Nemotron blocks {i}/{WINDOWS}", flush=True)
    files = {p.name: sha(p) for p in [dst, *parts(root)]}
    if stable(files) != FILES_SHA:
        raise ValueError(
            "pin mismatch: verify local files or switch to a fresh --raw directory"
        )
    write(
        root / "sources.json",
        dict(revisions=[NV[1], AP[1]], files=files, windows=list(blocks())),
    )
    print("source fingerprint", stable(files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--nemotron", type=Path, help="local pinned full tool_calling.jsonl")
    p.add_argument("--apigen", type=Path, help="local pinned full apigen-mt_5k.json")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    prepare(a.raw, a.workers, a.nemotron, a.apigen)


if __name__ == "__main__":
    main()
