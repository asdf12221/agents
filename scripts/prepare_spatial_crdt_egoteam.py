#!/usr/bin/env python3
"""Inspect or sample EgoTeam sim videos without downloading the 153 GB archive."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import os
import threading
import shutil
import urllib.request
import zipfile

URL = "https://hf-mirror.com/datasets/KPeng9510/EgoTeam/resolve/a84be20/sim_videos.zip"
SIZE = 153261495592
BLOCK = 1 << 20


class RangeFile(io.RawIOBase):
    def __init__(self, url, offset, size, cache):
        self.url, self.offset, self.size, self.cache, self.pos = url, offset, size, cache, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, pos, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_END: self.size, io.SEEK_CUR: self.pos}[whence] + pos
        if self.pos < 0:
            raise OSError("negative seek")
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        size = min(self.size - self.pos, size if size >= 0 else self.size)
        out = bytearray()
        while size > 0:
            global_pos = self.offset + self.pos
            start = global_pos // BLOCK * BLOCK
            end = min(SIZE - 1, start + BLOCK - 1)
            path = self.cache / f"{start}.block"
            if not path.is_file():
                req = urllib.request.Request(self.url + f"?block={start}", headers={"Range": f"bytes={start}-{end}"})
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(req, timeout=25) as r:
                            if r.status != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                                raise IOError("Remote did not return requested byte extent")
                            data = r.read(end - start + 1)
                        if len(data) != end - start + 1:
                            raise IOError("Truncated byte extent")
                        tmp = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.part")
                        tmp.write_bytes(data)
                        tmp.replace(path)
                        break
                    except (OSError, TimeoutError):
                        if attempt == 2:
                            raise
            data = path.read_bytes()
            idx = global_pos - start
            n = min(size, len(data) - idx)
            if n <= 0:
                raise IOError("Range file has invalid block")
            out += data[idx:idx + n]
            self.pos += n
            size -= n
        return bytes(out)


def members(cache, counts=(2, 3, 4)):
    remote = RangeFile(URL, 0, SIZE, cache)
    outer = zipfile.ZipFile(remote)
    for n in counts:
        member = outer.getinfo(f"videos/{('two','three','four')[n-2]}_habitat.zip")
        if member.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Cannot range-read compressed nested ZIP")
        remote.seek(member.header_offset)
        header = remote.read(30)
        name, extra = struct.unpack_from("<HH", header, 26)
        inner = RangeFile(URL, member.header_offset + 30 + name + extra, member.file_size, cache)
        yield n, zipfile.ZipFile(inner)


def export_group(n, z, qa, output, cache):
    tag = ("two", "three", "four")[n - 2]
    grouped = collections.defaultdict(dict)
    for m in z.infolist():
        p = Path(m.filename)
        mid = re.fullmatch(r"locobot(\d+)_cam\.mp4", p.name)
        if mid:
            grouped[p.parent.parent.name, p.parent.name][int(mid[1])] = m
    rows = json.load(qa.open(f"qa_docs/qa_habitat_{tag}.json"))
    candidates = collections.defaultdict(list)
    for r in rows:
        k = (r["scene"], r["exploration"])
        if set(grouped.get(k, ())) != set(range(1, n + 1)):
            continue
        if r["answer_format"] != "MC4" or len(r.get("choices", ())) != 4:
            continue
        if not isinstance(r["metadata"].get("t"), int):
            continue
        if r["axis"] not in {"Spatial", "Relational"}:
            continue
        candidates[k].append(r)
    # Prefer a short exploration containing multiple question types and complete camera inputs.
    keys = [k for k, rs in candidates.items() if len({r["qa_type"] for r in rs}) >= 3]
    k = min(keys, key=lambda k: (sum(m.file_size for m in grouped[k].values()), k))
    chosen = []
    for r in sorted(candidates[k], key=lambda r: (r["axis"] != "Relational", r["qa_type"], r["id"])):
        if r["qa_type"] not in {x["qa_type"] for x in chosen}:
            chosen.append(r)
        if len(chosen) == 3:
            break
    print(f"Selected {tag}: {k}, {sum(m.file_size for m in grouped[k].values())} video bytes", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)

    def download(pair):
        i, m = pair
        path = cache / f"{tag}-{i}.mp4"
        # Each worker has its own seek pointer; never use an archive path as a write target.
        f = z.fp
        with zipfile.ZipFile(RangeFile(f.url, f.offset, f.size, f.cache)) as nested:
            with nested.open(m.filename) as data, path.open("wb") as dest:
                shutil.copyfileobj(data, dest)
        return i, path

    with ThreadPoolExecutor(max_workers=n) as pool:
        videos = sorted(pool.map(download, grouped[k].items()))
    with (output / f"habitat_{tag}.jsonl").open("w") as f:
        for r in chosen:
            paths = []
            frame = r["metadata"]["t"] // 2
            for i, video in videos:
                name = f"images/{tag}-{r['id']}-r{i}.jpg"
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1", "-i", str(video),
                                "-vf", f"select=eq(n\\,{frame}),scale=480:480:force_original_aspect_ratio=decrease",
                                "-frames:v", "1", "-threads", "1", str(output / name)], check=True)
                if not (output / name).is_file():
                    raise ValueError(f"RGB video missing selected frame {frame}: {video}")
                paths.append(name)
            normalized = {chr(65 + i): re.sub(r"^[A-D][.)]\s*", "", c) for i, c in enumerate(r["choices"])}
            f.write(json.dumps(dict(id=f"ego-{tag}-{r['id']}", scene_id=k[0], exploration=k[1],
                                      category=r["qa_type"], answer=r["answer_key"], options=normalized,
                                      question=r["question"], images=paths, t=r["metadata"]["t"], frame_index=frame),
                               ensure_ascii=False) + "\n")
    print(f"Exported {tag}: {len(chosen)} examples", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--qa", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(args.qa) as qa:
        real = json.load(qa.open("qa_docs/realset.json"))
        print("Real QAs:", len(real["qas"]), "scenes:", len(real["samples"]), flush=True)
        for n, z in members(args.cache):
            print(n, len(z.infolist()), [(m.filename, m.file_size) for m in z.infolist()[:10]], flush=True)
            if args.output:
                export_group(n, z, qa, args.output, args.cache)


if __name__ == "__main__":
    main()
