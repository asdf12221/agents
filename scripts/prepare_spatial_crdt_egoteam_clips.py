#!/usr/bin/env python3
"""Export synchronized past-to-query RGB clips and nested 2/3/4-agent manifests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "videos", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    rows = [json.loads(s) for s in a.manifest.read_text().splitlines() if s.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate samples")
    jobs = {}
    for row in rows:
        key = row["scene_id"], row["exploration"]
        t = row["frame_index"]
        if t != row["t"] // 2 or len(row["images"]) != 4:
            raise ValueError(row["id"])
        frames = sorted({max(0, t-offset) for offset in (8, 4, 0)})
        for robot in range(1, 5):
            jobs.setdefault((*key, robot), set()).update(frames)
        row.update(clip_frame_indices=frames,
                   question="Each agent's frames are in chronological order and end at the query time. "
                   + row["question"],
                   images=[[f"frames/{key[0]}-{key[1]}-r{i}-f{n:04d}.jpg" for n in frames]
                           for i in range(1, 5)])
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "frames").mkdir()

    def export(item):
        (scene, run, robot), nums = item
        tag = f"{scene}-{run}-r{robot}"
        video = a.videos / f"{tag}.mp4"
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                         "-show_entries", "stream=avg_frame_rate,nb_frames,start_time",
                                         "-of", "json", str(video)], text=True)
        stream, = json.loads(probe)["streams"]
        if stream["avg_frame_rate"] != "5/1" or int(stream["nb_frames"]) <= max(nums) or float(stream["start_time"]) != 0:
            raise ValueError(f"Unexpected stream timing: {video}: {stream}")
        image_pattern = a.out / "frames" / (tag+"-decoded-%04d.jpg")
        frames = sorted(nums)
        expr = "+".join(f"eq(n\\,{i})" for i in frames)
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1",
                        "-i", str(video), "-vf", f"select={expr},scale=384:384:force_original_aspect_ratio=decrease",
                        "-vsync", "vfr", "-frames:v", str(len(frames)), "-threads", "1", str(image_pattern)],
                       check=True)
        for seq, frame in enumerate(frames, 1):
            image = a.out / "frames" / f"{tag}-f{frame:04d}.jpg"
            (a.out / "frames" / f"{tag}-decoded-{seq:04d}.jpg").rename(image)
        return tag, {"sha256": sha256(video.read_bytes()).hexdigest(), "stream": stream}

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        videos = dict(pool.map(export, sorted(jobs.items())))
    for n in (2, 3, 4):
        with (a.out / f"agents-{n}.jsonl").open("w") as out:
            for row in rows:
                subset = dict(row, images=row["images"][:n], archive_members=row["archive_members"][:n])
                out.write(json.dumps(subset, ensure_ascii=False) + "\n")
    meta = dict(parent_manifest_sha256=sha256(a.manifest.read_bytes()).hexdigest(), videos=videos,
                frame_offsets=[-8, -4, 0], fps=5, samples=len(rows),
                frame_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted((a.out/"frames").glob("*.jpg"))})
    (a.out / "sources.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
