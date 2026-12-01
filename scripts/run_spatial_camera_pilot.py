#!/usr/bin/env python3
"""Paired MaRiO pilot: image-only camera evidence and frozen QA replays."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation/spatial_crdt"))
from spatial_crdt.camera_geometry import (
    angular_error, check_cameras, check_pair, format_camera_context,
    fully_connected, image_features, relative_pose,
)

import cv2
import numpy as np


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dump(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def device():
    import torch
    if torch.cuda.device_count() != 1 or "RTX 4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Each worker must see exactly one RTX 4090")
    torch.set_num_threads(3)
    return torch


def extract(args):
    torch = device()
    from safetensors.torch import safe_open
    sys.path.insert(0, str(args.vggt_source))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT(enable_point=False, enable_track=False, enable_depth=True).eval()
    with safe_open(str(args.vggt_weights), framework="pt", device="cpu") as f:
        state = {k: f.get_tensor(k) for k in f.keys()
                 if k.startswith(("aggregator.", "camera_head.", "depth_head."))}
    model.load_state_dict(state, strict=True)
    del state
    model.requires_grad_(False).cuda()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    out = args.output / "vg"
    out.mkdir(parents=True, exist_ok=True)
    depth_out = args.depth_output
    if depth_out:
        depth_out.mkdir(parents=True, exist_ok=True)
    peak = 0
    for rec in rows(args.data)[args.shard:args.limit:args.shards]:
        target = out / (rec["id"] + ".json")
        if target.exists():
            continue
        paths = [str((args.data.parent / p).resolve()) for p in rec["images"]]
        img = load_and_preprocess_images(paths, mode="crop")
        pixels = img.mul(255).round().byte().permute(0, 2, 3, 1).numpy()
        n, _, h, w = img.shape
        img = img.cuda()
        begin = time.perf_counter()

        def infer(x, depth):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                head = model.depth_head
                if not depth:
                    model.depth_head = None
                try:
                    pred = model(x)
                finally:
                    model.depth_head = head
                e, k = pose_encoding_to_extri_intri(pred["pose_enc"].float(), image_size_hw=(h, w))
                d = pred["depth"][0, :, :, :, 0].float().cpu().numpy() if depth else None
                return e[0].cpu().numpy(), k[0].cpu().numpy(), d

        e, k, depth = infer(img, bool(depth_out))
        e_rev, k_rev, _ = infer(img.flip((0,)), False)
        e_rev, k_rev = e_rev[::-1], k_rev[::-1]
        check_cameras(e, k, n)
        check_cameras(e_rev, k_rev, n)
        features = image_features(pixels)
        checks = []
        for i, j in combinations(range(n), 2):
            a = relative_pose(e, i, j)
            b = relative_pose(e_rev, i, j)
            r, t = angular_error(a, b)
            support = check_pair(features[i], features[j], e, k, i, j)
            checks.append(dict(**support, reverse_rotation_deg=r, reverse_translation_deg=t,
                               stable=bool(r <= 15 and t is not None and t <= 30)))
        if depth_out:
            np.savez_compressed(depth_out / (rec["id"] + ".npz"), rgb=pixels,
                                vg_depth=depth.astype(np.float32))
            (depth_out / (rec["id"] + ".ready")).touch()
        peak = max(peak, torch.cuda.max_memory_reserved() / (1024**3))
        dump(target, dict(sample_id=rec["id"], image_sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths],
                          extrinsics=e.tolist(), intrinsics=k.tolist(), image_hw=[h, w],
                          axis_convention="OpenCV world-to-camera; arbitrary scale",
                          order_stable=all(row["stable"] for row in checks),
                          feature_connected=fully_connected(checks, n), pair_checks=checks,
                          elapsed_s=time.perf_counter() - begin, peak_cuda_reserved_gib=peak))
        print(f'{rec["id"]}: stable={all(row["stable"] for row in checks)}, '
              f'feature_connected={fully_connected(checks, n)}', flush=True)


def depth_compare(args):
    torch = device()
    sys.path.insert(0, str(args.depth_source))
    from depth_anything_v2.dpt import DepthAnythingV2
    from scipy.stats import spearmanr
    model = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
    model.load_state_dict(torch.load(args.depth_weights, map_location="cpu", weights_only=True))
    model.eval().cuda()
    out = args.output / "depth"
    out.mkdir(parents=True, exist_ok=True)
    for rec in rows(args.data)[args.shard:args.limit:args.shards]:
        target = out / (rec["id"] + ".json")
        if target.exists():
            continue
        path = args.depth_output / (rec["id"] + ".npz")
        deadline = time.monotonic() + 300
        while not path.with_name(path.stem + ".ready").exists():
            if time.monotonic() > deadline:
                raise TimeoutError(path)
            time.sleep(1)
        with np.load(path) as f, torch.inference_mode():
            pairs = []
            for img, depth in zip(f["rgb"], f["vg_depth"]):
                # Relative Depth Anything predicts larger values for nearer pixels.
                relative = model.infer_image(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                near_vg = -depth[12:-12:6, 12:-12:6].ravel()
                near_da = relative[12:-12:6, 12:-12:6].ravel()
                mask = np.isfinite(near_vg) & np.isfinite(near_da)
                r = spearmanr(near_vg[mask], near_da[mask]).statistic if mask.sum() >= 20 else np.nan
                pairs.append(float(r) if np.isfinite(r) else None)
        dump(target, dict(sample_id=rec["id"], inverse_depth_spearman=pairs,
                          peak_cuda_reserved_gib=torch.cuda.max_memory_reserved() / (1024**3)))
        print(rec["id"], pairs, flush=True)


def extract_da3(args):
    torch = device()
    sys.path.insert(0, str(args.da3_source / "src"))
    from depth_anything_3.cfg import create_object
    from depth_anything_3.utils.io.input_processor import InputProcessor
    from depth_anything_3.utils.io.output_processor import OutputProcessor
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    config = json.loads((args.da3_weights / "config.json").read_text())["config"]
    model = create_object(OmegaConf.create(config))
    state = load_file(str(args.da3_weights / "model.safetensors"))
    if not all(k.startswith("model.") for k in state):
        raise ValueError("Unexpected DA3 hub checkpoint prefix")
    # This released checkpoint omits three unused aux projections; the official
    # forward accesses only output_conv2_aux[-1]. Reject all other discrepancies.
    state_report = model.load_state_dict({k.removeprefix("model."): value for k, value in state.items()}, strict=False)
    unused = {f"head.scratch.output_conv2_aux.{i}.2.{p}" for i in (1, 2, 3) for p in ("weight", "bias")}
    if set(state_report.missing_keys) - unused or state_report.unexpected_keys:
        raise ValueError(f"Unexpected DA3 checkpoint mismatch: {state_report}")
    del state
    model.eval().cuda()
    preprocess = InputProcessor()
    postprocess = OutputProcessor()

    def infer(paths):
        x, _, _ = preprocess(paths, None, None, 518, "upper_bound_resize")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = postprocess(model(x.cuda()[None].float(), None, None, [], False, False, "first"))
        rgb = x.permute(0, 2, 3, 1).numpy() * [.229, .224, .225] + [.485, .456, .406]
        return pred, (255 * np.clip(rgb, 0, 1)).astype(np.uint8)

    out = args.output / "da3"
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    for rec in rows(args.data)[args.shard:args.limit:args.shards]:
        target = out / (rec["id"] + ".json")
        if target.exists():
            continue
        paths = [str((args.data.parent / p).resolve()) for p in rec["images"]]
        begin = time.perf_counter()
        pred, pixels = infer(paths)
        rev, _ = infer(paths[::-1])
        e, k = pred.extrinsics[:, :3], pred.intrinsics
        e_rev, k_rev = rev.extrinsics[::-1, :3], rev.intrinsics[::-1]
        n, h, w, _ = pixels.shape
        check_cameras(e, k, n)
        check_cameras(e_rev, k_rev, n)
        features = image_features(pixels)
        checks = []
        for i, j in combinations(range(n), 2):
            a, b = relative_pose(e, i, j), relative_pose(e_rev, i, j)
            r, t = angular_error(a, b)
            support = check_pair(features[i], features[j], e, k, i, j)
            checks.append(dict(**support, reverse_rotation_deg=r, reverse_translation_deg=t,
                               stable=bool(r <= 15 and t is not None and t <= 30)))
        dump(target, dict(sample_id=rec["id"], image_sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths],
                          extrinsics=e.tolist(), intrinsics=k.tolist(), image_hw=[h, w],
                          axis_convention="OpenCV world-to-camera; arbitrary scale",
                          order_stable=all(row["stable"] for row in checks),
                          feature_connected=fully_connected(checks, n), pair_checks=checks,
                          elapsed_s=time.perf_counter() - begin, peak_cuda_reserved_gib=torch.cuda.max_memory_reserved() / (1024**3)))
        print(rec["id"], flush=True)


def replay(args):
    from spatial_crdt.coordinator import extract_mcq_letter
    from spatial_crdt.vlm_backend import HFQwen3VLBackend
    device()
    model = HFQwen3VLBackend(model_name=str(args.model), constrain_choices=True)
    out = args.output / ("qa" if args.geometry == "vg" else "qa_da3")
    out.mkdir(parents=True, exist_ok=True)
    modes = ("spatial_crdt_full", "centralized_concat")
    references = {m: {r["sample_id"]: r for r in rows(args.baseline / f"traces_{m}.jsonl")} for m in modes}
    for rec in rows(args.data)[args.shard:args.limit:args.shards]:
        sid = rec["id"]
        target = out / (sid + ".json")
        if target.exists():
            continue
        geo_path = args.output / args.geometry / (sid + ".json")
        deadline = time.monotonic() + 300
        while not geo_path.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(geo_path)
            time.sleep(1)
        geo = json.loads(geo_path.read_text())
        camera = format_camera_context(geo)
        outputs = {}
        for mode in modes:
            old = references[mode][sid]
            finals = [call for call in old["calls"] if call["role"] == "final_answer"]
            if len(finals) != 1:
                raise ValueError(f"Expected exactly one final readout: {sid} {mode}")
            final = finals[0]
            context = "\n\n" + camera
            augmented = final["prompt"].replace("\nAnswer with Final Answer: X.", context + "\nAnswer with Final Answer: X.", 1)
            if augmented == final["prompt"]:
                raise ValueError(f"Unknown prompt shape: {sid} {mode}")

            def score(prompt):
                text = model.generate(system_prompt=final["system"], user_prompt=prompt,
                                      image_paths=final["image_paths"], choices=tuple(rec["options"]))
                return dict(choice=extract_mcq_letter(text, list(rec["options"])), usage=model.last_usage)

            natural = score(final["prompt"])
            if natural["choice"] != old["predicted_answer"]:
                raise RuntimeError(f"Baseline changed on replay: {sid} {mode}")
            assisted = score(augmented)
            gated = assisted["choice"] if geo["feature_connected"] and geo["order_stable"] else natural["choice"]
            outputs[mode] = dict(baseline=natural, **{("vggt" if args.geometry == "vg" else "da3"): assisted},
                                 gated_choice=gated, old_scene_frozen=True)
        dump(target, dict(sample_id=sid, category=rec["category"], ground_truth=old["ground_truth"],
                          outputs=outputs, camera_context=camera))
        print(sid, {k: (v["baseline"]["choice"], v["vggt" if args.geometry == "vg" else "da3"]["choice"])
                    for k, v in outputs.items()}, flush=True)


def summarize(args):
    manifest = rows(args.data)[:args.limit]
    read = lambda d, s: json.loads((args.output / d / (s["id"] + ".json")).read_text())
    camera = [read(args.geometry, rec) for rec in manifest]
    qa = [read("qa" if args.geometry == "vg" else "qa_da3", rec) for rec in manifest]
    assisted_name = "vggt" if args.geometry == "vg" else "da3"
    depth = [read("depth", rec) for rec in manifest if (args.output / "depth" / (rec["id"] + ".json")).exists()]
    pairs = [p for r in camera for p in r["pair_checks"]]
    ranks = [v for r in depth for v in r["inverse_depth_spearman"] if v is not None]
    result = dict(
        n=len(manifest), camera_order_stable=sum(r["order_stable"] for r in camera),
        camera_feature_connected=sum(r["feature_connected"] for r in camera),
        camera_gated=sum(r["feature_connected"] and r["order_stable"] for r in camera),
        camera_pairs=len(pairs), camera_pairs_supported=sum(p["supported"] for p in pairs),
        camera_median_order_rotation_deg=float(np.median([p["reverse_rotation_deg"] for p in pairs])),
        camera_peak_cuda_reserved_gib=max(r["peak_cuda_reserved_gib"] for r in camera),
        depth_n=len(depth), depth_views=len(ranks),
        depth_peak_cuda_reserved_gib=max((r["peak_cuda_reserved_gib"] for r in depth), default=None),
        median_depth_rank_correlation=float(np.median(ranks)) if ranks else None,
        qa={})
    for mode in qa[0]["outputs"]:
        groups = {"all": qa} | {k: [r for r in qa if r["category"] == k]
                                for k in sorted({r["category"] for r in qa})}
        result["qa"][mode] = {}
        for group, subset in groups.items():
            counter = Counter()
            for r in subset:
                v, ans = r["outputs"][mode], r["ground_truth"]
                base, aug = v["baseline"]["choice"] == ans, v[assisted_name]["choice"] == ans
                counter.update(dict(baseline=int(base), **{assisted_name: int(aug)}, gated=int(v["gated_choice"] == ans),
                                    new_correct=int(aug and not base), lost_correct=int(base and not aug)))
            result["qa"][mode][group] = dict(n=len(subset), **counter)
    if args.geometry == "da3":
        model_agreement = [angular_error(relative_pose(np.asarray(d["extrinsics"]), i, j),
                                         relative_pose(np.asarray(v["extrinsics"]), i, j))
                           for d, v in zip(camera, (read("vg", rec) for rec in manifest))
                           for i, j in combinations(range(len(d["extrinsics"])), 2)]
        result["da3_vs_vggt_median_rotation_deg"] = float(np.median([r for r, _ in model_agreement]))
        result["da3_vs_vggt_median_translation_direction_deg"] = float(np.median([t for _, t in model_agreement
                                                                                if t is not None]))
        for key in tuple(result):
            if key.startswith("depth_") or key == "median_depth_rank_correlation":
                result.pop(key)
    dump(args.output / ("summary.json" if args.geometry == "vg" else "summary_da3.json"), result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "extract-da3", "depth", "replay", "summary"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--geometry", choices=["vg", "da3"], default="vg")
    for v in ("vggt-source", "vggt-weights", "depth-source", "depth-weights", "depth-output", "baseline", "model",
              "da3-source", "da3-weights"):
        parser.add_argument("--" + v, type=Path)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.limit <= 0:
        parser.error("Invalid shard or sample limit")
    {"extract": extract, "extract-da3": extract_da3, "depth": depth_compare,
     "replay": replay, "summary": summarize}[args.stage](args)
