#!/usr/bin/env python3
"""Replay saved v3 traces and measure logical application payload (no network headers)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

from summarize_spatial_crdt_v3 import load
from spatial_crdt_v3_geometry import cached_edges, validate_rgb


def measure(run, source, tokenizer_path, expected):
    from tokenizers import Tokenizer
    tokenize = Tokenizer.from_file(str(tokenizer_path))

    sys.path.insert(0, str(source.resolve()))
    from spatial_crdt.coordinator import SpatialCRDTCoordinator
    from spatial_crdt.datasets import load_mario_jsonl

    rows, shards = load(run, source, expected)
    if shards[0]["dataset"] != "mario":
        raise ValueError("This payload replay expects the MaRiO manifest")
    samples = {s.sample_id: s for s in load_mario_jsonl(shards[0]["manifest"])}

    class Pose:
        def __init__(self, name):
            self.source_name = name

        def estimate_edges(self, sample):
            if self.source_name == "none":
                return []
            record = json.loads((Path(shards[0]["pose_dir"]) / f"{sample.sample_id}.json").read_bytes())
            validate_rgb(sample, record)
            return cached_edges(sample, record, self.source_name)

    class Replay:
        def __init__(self, calls):
            self.calls = iter(calls)
            self.text = defaultdict(list)

        def generate(self, system_prompt, user_prompt, image_paths=(), temperature=0.,
                     max_tokens=1024, json_schema=None, metadata=None):
            call = next(self.calls)
            role = (metadata or {}).get("role")
            agent = (metadata or {}).get("agent_id")
            phase = (metadata or {}).get("round", 0)
            if (role, agent, phase, system_prompt, user_prompt, list(image_paths)) != (
                    call["role"], call["agent"], call["round"], call["system_prompt"], call["user_prompt"], call["images"]):
                raise ValueError("A replay request differs from the recorded request")
            if role == "nl_debate_turn":
                self.text["discussion"].append(f"[{agent} r{phase}]: {call['raw']}")
            if role == "patch_repair" and not call["retry"]:
                self.text["repair_requests"].append(user_prompt)
            return call["raw"]

    class Coordinator(SpatialCRDTCoordinator):
        def _emit_patch_with_retry(self, *args, **kwargs):
            patch = super()._emit_patch_with_retry(*args, **kwargs)
            payload = json.dumps(dict(agent_id=patch.agent_id, round_idx=patch.round_idx,
                                      view_summary=patch.view_summary, ops=[o.to_dict() for o in patch.ops]), sort_keys=True)
            self.backend.text["accepted_patches"].append(payload)
            return patch

    all_rows, groups = [], defaultdict(list)
    for (sid, schema, pose, mode), raw in rows.items():
        sample = samples[sid]
        backend = Replay(raw["calls"])
        echo = Coordinator(backend, pose_estimator=Pose(pose), schema_mode=schema, max_repair_rounds=1, max_patch_tokens=1024).run_sample(sample, mode)
        if next(backend.calls, None) is not None or (echo.predicted_answer, echo.scene_code) != (raw["predicted_answer"], raw["scene_code"]):
            raise ValueError(f"Replay differs: {sid}, {schema}, {mode}")
        text_tokens = 0
        text_bytes = 0
        breakdown = {}
        for part, values in backend.text.items():
            tokens = sum(len(x.ids) for x in tokenize.encode_batch(values, add_special_tokens=False))
            size = sum(len(x.encode("utf-8")) for x in values)
            breakdown[part] = dict(tokens=tokens, bytes=size)
            text_tokens += tokens
            text_bytes += size
        image_bytes = sum(Path(p).stat().st_size for a in sample.agents[1:] for p in a.image_paths) if mode == "centralized_concat" else 0
        pose_rgb_bytes = sum(Path(a.image_paths[0]).stat().st_size for a in sample.agents[1:]) if pose.startswith("vggt") else 0
        tr = dict(sample_id=sid, schema=schema, pose=pose, mode=mode, correct=raw["correct"], text_tokens=text_tokens,
                  text_bytes=text_bytes, peer_image_bytes=image_bytes, pose_rgb_bytes_if_centralized=pose_rgb_bytes,
                  total_payload_bytes=text_bytes + image_bytes + pose_rgb_bytes, components=breakdown)
        all_rows.append(tr)
        groups[schema, pose, mode].append(tr)
    result = dict(rows=all_rows, groups={})
    for (schema, pose, mode), cohort in groups.items():
        result["groups"].setdefault(schema, {}).setdefault(pose, {})[mode] = dict(
            n=len(cohort), correct=sum(r["correct"] for r in cohort),
            **{f"mean_{k}": mean(r[k] for r in cohort) for k in ("text_tokens", "total_payload_bytes", "pose_rgb_bytes_if_centralized")})
    return result


def plot(groups, output):
    import matplotlib.pyplot as plt
    labels = ("Single", "Centralized", "NL debate", "CRDT raw", "+ audit", "+ repair")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained", sharey=True)
    palette = plt.get_cmap("tab10").colors
    points = ([], [])
    for i, (mode, row) in enumerate(groups.items()):
        y = 100 * row["correct"] / row["n"]
        cost = row["mean_total_payload_bytes"]
        points[1].append((cost, y))
        axes[1].scatter(cost, y, color=palette[i], label=labels[i], s=75, zorder=3)
        if mode != "centralized_concat":
            cost = row["mean_text_tokens"]
            points[0].append((cost, y))
            axes[0].scatter(cost, y, color=palette[i], s=75, zorder=3)
    axes[0].set(xlabel="Qwen tokenizer tokens / question", ylabel="Accuracy (%)", title="Text-only exchanges")
    axes[1].set(xlabel="Application payload bytes / question", title="Text + other views", xscale="symlog")
    for ax, cloud in zip(axes, points):
        frontier = []
        for point in sorted(cloud, key=lambda v: (v[0], -v[1])):
            if not frontier or point[1] > frontier[-1][1]:
                frontier.append(point)
        if len(frontier) > 1:
            ax.plot(*zip(*frontier), color="0.58", linestyle="--", linewidth=1.2)
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("SpatialCRDT v3 — MaRiO-200, no camera poses")
    for ext in ("png", "svg"):
        fig.savefig(output / f"communication-accuracy.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-n", type=int, required=True)
    args = p.parse_args()
    r = measure(args.run, args.source, args.tokenizer, args.expected_n)
    (args.output / "payloads.json").write_text(json.dumps(r, indent=2) + "\n")
    plot(r["groups"]["discrete_bearing"]["none"], args.output)
