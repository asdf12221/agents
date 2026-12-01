#!/usr/bin/env python3
"""Prepare deterministic, stratified real-image pilots from local release files."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import random
import re
import subprocess


def vsi(source, output, n, seed, frame_count, exclude_ids=frozenset(), exclude_scenes=frozenset(), *, selected_ids=None):
    pools = defaultdict(list)
    for line in (source / "test.jsonl").open():
        r = json.loads(line)
        sid = f'{r["dataset"]}-{r["scene_name"]}'
        if (r.get("options") and r["ground_truth"] in tuple("ABCDEF")
                and f'vsi-{r["id"]}' not in exclude_ids and sid not in exclude_scenes):
            pools[r["dataset"], r["question_type"]].append(r)
    rows = (pick(pools, n, seed, lambda r: (r["dataset"], r["scene_name"])) if selected_ids is None
            else pick_ids(pools, "vsi", selected_ids))
    for r in rows:
        key = f'{r["dataset"]}-{r["scene_name"]}'
        path = source / "videos" / r["dataset"] / (r["scene_name"] + ".mp4")
        duration = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1", str(path)]))
        images, times = [], []
        for i in range(frame_count):
            t = duration * (i + 0.5) / frame_count
            filename = f"images/{key}-{i:02d}.jpg"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1", "-ss", f"{t:.6f}",
                            "-i", str(path), "-frames:v", "1", "-vf", "scale=480:480:force_original_aspect_ratio=decrease",
                            "-q:v", "3", "-threads", "1", str(output / filename)], check=True)
            if not (output / filename).stat().st_size:
                raise ValueError(f"Missing extracted frame at {t}: {path}")
            images.append(filename)
            times.append(round(t, 6))
        yield dict(id=f'vsi-{r["id"]}', scene_id=key, category=r["question_type"], question=r["question"],
                   options={o[0]: o[2:].strip() for o in r["options"]}, answer=r["ground_truth"],
                   images=images, video=str(path), timestamps_s=times)


def pick(pools, n, seed, scene):
    rng = random.Random(seed)
    keys = sorted(pools)
    for values in pools.values():
        rng.shuffle(values)
    rng.shuffle(keys)
    picked, seen = [], set()
    while len(picked) < n and any(pools.values()):
        for key in keys:
            while pools[key]:
                r = pools[key].pop()
                group = scene(r)
                if group not in seen:
                    picked.append(r)
                    seen.add(group)
                    break
            if len(picked) == n:
                return picked
    if len(picked) != n:
        raise ValueError(f"Only {len(picked)} eligible distinct scenes for requested n={n}")
    return picked


def pick_ids(pools, prefix, ids):
    by_id = {f"{prefix}-{r['id']}": r for pool in pools.values() for r in pool}
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("ID selection must be nonempty and unique")
    missing = set(ids) - by_id.keys()
    if missing:
        raise ValueError(f"{len(missing)} selected IDs not in the eligible source rows: {sorted(missing)[:5]}")
    return [by_id[i] for i in ids]


def image_save(payload, path):
    from PIL import Image
    if isinstance(payload, dict):
        payload = payload["bytes"]
    with Image.open(BytesIO(payload)) as im:
        im = im.convert("RGB")
        im.thumbnail((672, 672))
        im.save(path, quality=93, optimize=True)


def mmsi(source, output, n, seed, exclude_ids=frozenset()):
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(source)
    rows = parquet.read(columns=["id", "question_type", "question", "answer"]).to_pylist()
    pools = defaultdict(list)
    for i, r in enumerate(rows):
        if f'mmsi-{r["id"]}' in exclude_ids:
            continue
        prefix, _, raw = r["question"].partition("\nOptions:")
        options = list(re.finditer(r"(?:^|,\s*|\n)\s*([A-F])[:.)]\s*(.*?)(?=,\s*[A-F][:.)]|\n\s*[A-F][:.)]|$)", raw, re.S))
        if len(options) < 2:
            continue
        r["index"] = i
        r["options"] = {m[1]: m[2].strip() for m in options}
        r["question"] = prefix.rstrip()
        if r["answer"] in r["options"]:
            pools[r["question_type"]].append(r)
    subset = pick(pools, n, seed, lambda r: r["id"])
    payloads = parquet.read(columns=["images"])["images"]
    for r in subset:
        rid = r["id"]
        paths = []
        for i, payload in enumerate(payloads[r["index"]].as_py()):
            name = f"images/mmsi-{rid}-{i}.jpg"
            image_save(payload, output / name)
            paths.append(name)
        yield dict(id=f"mmsi-{rid}", category=r["question_type"], options=r["options"],
                   question=r["question"], answer=r["answer"], images=paths)


def mario(source, output, n, seed, exclude_ids=frozenset(), exclude_views=frozenset(), normalize_answer=False, *, selected_ids=None):
    import pyarrow.parquet as pq
    paths = sorted(source.glob("*.parquet")) if source.is_dir() else [source]
    pools = defaultdict(list)
    for j, path in enumerate(paths):
        table = pq.ParquetFile(path)
        cols = ["id", "skill", "num_agents", "image_paths", "choices", "ground_truth", "question"]
        for i, r in enumerate(table.read(columns=cols).to_pylist()):
            if f'mario-{r["id"]}' in exclude_ids or tuple(sorted(r["image_paths"])) in exclude_views:
                continue
            r["shard"], r["row"] = j, i
            pools[r["skill"], r["num_agents"]].append(r)
    subset = (pick(pools, n, seed, lambda r: tuple(sorted(r["image_paths"]))) if selected_ids is None
              else pick_ids(pools, "mario", selected_ids))
    selected = defaultdict(list)
    for i, r in enumerate(subset):
        selected[r["shard"]].append((i, r))
    out = {}
    for j, items in selected.items():
        table = pq.ParquetFile(paths[j]).read(columns=["image_1", "image_2", "image_3"])
        for i, r in items:
            rid = r["id"]
            images = []
            for k, orig in enumerate(r["image_paths"], 1):
                name = f"images/mario-{rid}-{k}.jpg"
                image_save(table[f"image_{k}"][r["row"]].as_py(), output / name)
                images.append(name)
            choices = r["choices"]
            options = {}
            for k, choice in enumerate(choices):
                m = re.fullmatch(r"([A-F])[:.)]\s*(.*)", choice, re.S)
                letter = chr(65 + k)
                options[letter] = m[2] if m and m[1] == letter else choice
            answer = str(r["ground_truth"]).strip()
            m = re.match(r"^([A-F])[:.)]\s", answer)
            if m:
                answer = m[1]
            if normalize_answer and answer.upper() not in options:
                matches = [k for k, v in options.items() if v.strip().casefold() == answer.casefold()]
                if len(matches) != 1:
                    raise ValueError(f"Cannot map answer uniquely to an option for MaRiO {rid}: {answer!r}")
                answer = matches[0]
            elif normalize_answer:
                answer = answer.upper()
            out[i] = dict(id=f"mario-{rid}", scene_id="|".join(sorted(r["image_paths"])), category=r["skill"],
                          options=options, question=r["question"], answer=answer, images=images,
                          shard=paths[j].name, original_images=r["image_paths"])
    for i in range(len(subset)):
        yield out[i]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["vsi", "mmsi", "mario"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--samples", type=int)
    selection.add_argument("--ids", type=Path, help="Read frozen IDs in order from an input-inventory JSON (VSI or MaRiO).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--exclude", type=Path, help="Exclude IDs and MaRiO view groups or VSI videos from a previous JSONL.")
    p.add_argument("--normalize-answer", action="store_true", help="Map MaRiO ground truth to option letters for v1.")
    args = p.parse_args()
    if args.ids and (args.dataset == "mmsi" or args.exclude):
        p.error("--ids is limited to VSI and MaRiO and cannot be combined with --exclude")
    selected_ids = [r["id"] for r in json.loads(args.ids.read_text())["rows"]] if args.ids else None
    if args.frames < 2:
        p.error("--frames must be at least 2")
    old = [json.loads(line) for line in args.exclude.read_text().splitlines() if line.strip()] if args.exclude else []
    ids = {r["id"] for r in old}
    views = {tuple(sorted(r["original_images"])) for r in old if r.get("original_images")}
    (args.output / "images").mkdir(exist_ok=True, parents=True)
    if args.dataset == "vsi":
        rows = vsi(args.source, args.output, args.samples, args.seed, args.frames, ids,
                   {r.get("scene_id") for r in old}, selected_ids=selected_ids)
    elif args.dataset == "mmsi":
        rows = mmsi(args.source, args.output, args.samples, args.seed, ids)
    else:
        rows = mario(args.source, args.output, args.samples, args.seed, ids, views,
                     args.normalize_answer, selected_ids=selected_ids)
    with (args.output / "samples.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
