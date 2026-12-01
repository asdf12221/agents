#!/usr/bin/env python3
"""Build nested two/four-view RGB samples from the same EgoTeam episodes."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

from prepare_spatial_crdt_egoteam import RangeFile, members

QA_SHA256 = "b9dfe890e32ee05e5633b14640309da3673c5bb830f518dbbf980e9305e82657"
TYPES = ("QA-02", "QA-04")


def select(z, rows, scenes, excluded_scenes=()):
    grouped = defaultdict(dict)
    for member in z.infolist():
        p = Path(member.filename)
        if m := re.fullmatch(r"locobot([1-4])_cam\.mp4", p.name):
            grouped[p.parent.parent.name, p.parent.name][int(m[1])] = member
    candidates = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = row["scene"], row["exploration"]
        md = row["metadata"]
        if (row["qa_type"] in TYPES and row["answer_format"] == "MC4"
                and len(row["choices"]) == 4 and row["answer_key"] in list("ABCD")
                and type(md.get("t")) is int and md["t"] >= 0
                and {md.get("r1"), md.get("r2")} == {1, 2}
                and set(grouped.get(key, ())) == {1, 2, 3, 4}):
            candidates[key][row["qa_type"]].append(row)
    selected, seen = [], set(excluded_scenes)
    keys = sorted(candidates, key=lambda k: (sum(m.compress_size for m in grouped[k].values()), k))
    for key in keys:
        if key[0] in seen or set(candidates[key]) != set(TYPES):
            continue
        # Stable ID choice independent of model outputs and answer.
        chosen = [min(candidates[key][kind], key=lambda r: r["id"]) for kind in TYPES]
        selected.append((key, chosen, grouped[key]))
        seen.add(key[0])
        if len(selected) == scenes:
            return selected
    raise ValueError(f"Only {len(selected)} eligible distinct scenes")


def prepare(args):
    if sha256(args.qa.read_bytes()).hexdigest() != QA_SHA256:
        raise ValueError("Unexpected QA archive SHA-256")
    args.cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.qa) as qa, next(members(args.cache, (4,)))[1] as z:
        excluded = {json.loads(line)["scene_id"] for line in args.exclude_manifest.read_text().splitlines()
                    if line.strip()} if args.exclude_manifest else set()
        selected = select(z, json.load(qa.open("qa_docs/qa_habitat_four.json")), args.scenes, excluded)
        for key, chosen, views in selected:
            print(key, [r["id"] for r in chosen], sum(m.compress_size for m in views.values()), flush=True)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "images").mkdir(exist_ok=True)
        f = z.fp

        def export(job):
            key, chosen, robot, member = job
            video = args.cache / f"{key[0]}-{key[1]}-r{robot}.mp4"
            if not video.is_file() or video.stat().st_size != member.file_size:
                tmp = video.with_suffix(".part")
                with zipfile.ZipFile(RangeFile(f.url, f.offset, f.size, f.cache)) as nested:
                    with nested.open(member.filename) as src, tmp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                tmp.replace(video)
            for row in chosen:
                frame = row["metadata"]["t"] // 2
                image = args.output / f"images/{row['id']}-r{robot}.jpg"
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1", "-i", str(video),
                                "-vf", f"select=eq(n\\,{frame}),scale=480:480:force_original_aspect_ratio=decrease",
                                "-frames:v", "1", "-threads", "1", str(image)], check=True)
                if not image.is_file() or not image.stat().st_size:
                    raise ValueError(f"Missing frame {frame}: {video}")
            print("extracted", key, robot, flush=True)

        jobs = [(key, chosen, robot, member) for key, chosen, views in selected for robot, member in views.items()]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(export, jobs))
        records = []
        for key, chosen, views in selected:
            for row in chosen:
                t = row["metadata"]["t"]
                records.append(dict(id=row["id"], scene_id=key[0], exploration=key[1], category=row["qa_type"],
                                    t=t, frame_index=t // 2, answer=row["answer_key"],
                                    question="Robot 1 is agent_0; Robot 2 is agent_1. " + row["question"],
                                    options={letter: re.sub(r"^[A-D][.)]\s*", "", choice)
                                             for letter, choice in zip("ABCD", row["choices"])},
                                    images=[f"images/{row['id']}-r{i}.jpg" for i in range(1, 5)],
                                    archive_members=[views[i].filename for i in range(1, 5)]))
        for n in (2, 4):
            lines = [json.dumps(dict(row, images=row["images"][:n]), ensure_ascii=False) for row in records]
            (args.output / f"views-{n}.jsonl").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument("--exclude-manifest", type=Path, help="Hold out all scene IDs in an earlier JSONL")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.scenes, args.workers) < 1:
        parser.error("scenes and workers must be positive")
    prepare(args)
