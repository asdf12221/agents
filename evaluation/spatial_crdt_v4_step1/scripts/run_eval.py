#!/usr/bin/env python3
"""CLI runner for SpatialCRDT v4 (Step-1) with single-factor ablation flags."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from spatial_crdt.coordinator import SpatialCRDTCoordinator
from spatial_crdt.datasets import (
    build_synthetic_multiview_dataset,
    load_mario_jsonl,
    load_vsibench_multiview_jsonl,
)
from spatial_crdt.evaluator import paired_bootstrap_ci, summarize_traces
from spatial_crdt.pose_estimator import (
    BasePoseEstimator,
    CachedPoseEstimator,
    GTOraclePoseEstimator,
    NonePoseEstimator,
    VGGTPoseEstimator,
)
from spatial_crdt.render_gt_bench import generate_rendered_gt_benchmark
from spatial_crdt.vlm_backend import (
    HFQwen3VLBackend,
    MockSpatialBackend,
    OpenAICompatibleVLMBackend,
)

ALL_MODES = [
    "single_view",
    "centralized_concat",
    "nl_debate",
    "crdt_raw",
    "crdt_audit_only",
    "spatial_crdt_full",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SpatialCRDT v4 (Step-1) evaluation.")
    parser.add_argument("--dataset", choices=["synthetic", "rendered_gt", "mario", "vsibench_multiview"], default="synthetic")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--image-root", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument("--schema", choices=["discrete_bearing", "continuous_xy"], default="discrete_bearing")
    parser.add_argument("--pose-source", choices=["none", "gt_oracle", "vggt", "vlm_guess"], default="none")
    parser.add_argument("--pose-cache", type=str, default=None)
    parser.add_argument("--vggt-checkpoint", type=str, default="facebook/VGGT-1B")
    parser.add_argument("--vggt-device", type=str, default="cuda:0")
    parser.add_argument("--no-compact-patch", action="store_true", help="Disable compact wire schema (revert to verbose v3 JSON).")
    parser.add_argument("--no-final-anchor-image", action="store_true", help="Omit Agent 0 private image in final readout (revert to text-only).")
    parser.add_argument("--no-disconnected-occlusion", action="store_true", help="Disable dispatching occlusion queries when disconnected.")
    parser.add_argument("--backend", choices=["mock", "vllm", "hf"], default="mock")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES)
    parser.add_argument("--max-repair-rounds", type=int, default=1)
    parser.add_argument("--max-patch-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs/spatial_crdt_v4_step1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "synthetic":
        samples = build_synthetic_multiview_dataset(num_samples=args.num_samples, seed=args.seed)
    elif args.dataset == "rendered_gt":
        jsonl_path = (
            Path(args.data_path)
            if args.data_path
            else generate_rendered_gt_benchmark(str(out_dir / "rendered_gt_data"), num_scenes=args.num_samples, seed=args.seed)
        )
        samples = load_mario_jsonl(str(jsonl_path), image_root=args.image_root or str(jsonl_path.parent), limit=args.num_samples, dataset_name="rendered_gt")
    elif args.dataset == "mario":
        if not args.data_path:
            raise SystemExit("--data-path is required when --dataset=mario")
        samples = load_mario_jsonl(args.data_path, image_root=args.image_root, limit=args.num_samples)
    else:
        if not args.data_path:
            raise SystemExit("--data-path is required when --dataset=vsibench_multiview")
        samples = load_vsibench_multiview_jsonl(args.data_path, frames_root=args.image_root, num_agents=args.num_agents, limit=args.num_samples)

    if args.backend == "mock":
        backend = MockSpatialBackend(inject_hallucination=True)
    elif args.backend == "vllm":
        backend = OpenAICompatibleVLMBackend(model=args.model, base_url=args.base_url, use_guided_json=True)
    else:
        backend = HFQwen3VLBackend(model_name=args.model)

    allow_vlm_guess = False
    estimator: BasePoseEstimator
    if args.pose_source == "gt_oracle":
        estimator = GTOraclePoseEstimator()
    elif args.pose_source == "vggt":
        estimator = VGGTPoseEstimator(checkpoint=args.vggt_checkpoint, device=args.vggt_device)
    elif args.pose_source == "vlm_guess":
        estimator = NonePoseEstimator()
        allow_vlm_guess = True
    else:
        estimator = NonePoseEstimator()

    if args.pose_cache:
        estimator = CachedPoseEstimator(estimator, args.pose_cache)

    coordinator = SpatialCRDTCoordinator(
        backend=backend,
        pose_estimator=estimator,
        schema_mode=args.schema,
        allow_vlm_pose_guess=allow_vlm_guess,
        compact_patch=not args.no_compact_patch,
        final_include_anchor_image=not args.no_final_anchor_image,
        dispatch_occlusion_when_disconnected=not args.no_disconnected_occlusion,
        max_repair_rounds=args.max_repair_rounds,
        max_patch_tokens=args.max_patch_tokens,
        retry_on_bad_patch=True,
        verify_order_invariance=True,
        seed=args.seed,
    )

    all_traces = {}
    summary = {}
    for mode in args.modes:
        traces = [coordinator.run_sample(s, mode=mode) for s in samples]
        all_traces[mode] = traces
        summary[mode] = summarize_traces(traces)
        with (out_dir / f"traces_{mode}.jsonl").open("w", encoding="utf-8") as f:
            for t in traces:
                f.write(
                    json.dumps(
                        {
                            "sample_id": t.sample_id,
                            "mode": t.mode,
                            "schema": t.schema_mode,
                            "pose_source": t.pose_source,
                            "predicted": t.predicted_answer,
                            "gt": t.ground_truth,
                            "correct": t.correct,
                            "missing_answer": t.missing_answer,
                            "comm_tokens": t.comm_tokens,
                            "wire_bytes": t.wire_bytes_total,
                            "rounds_used": t.rounds_used,
                            "audit_r0": t.audit_status_round0,
                            "audit_final": t.audit_status_final,
                            "geo_consistent": t.geo_consistent,
                            "order_invariant": t.order_invariant,
                            "ops_final": t.total_ops_final,
                            "retracted_dots": t.retracted_relation_dots_count,
                            "occlusion_dispatched": t.occlusion_queries_dispatched,
                            "yaw_mae_deg": t.yaw_mae_deg,
                            "xy_rmse_m": t.xy_rmse_m,
                            "bearing_acc": t.bearing_acc,
                            "entity_coverage": t.entity_coverage,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    paired = {}
    if "spatial_crdt_full" in all_traces:
        for base_mode in args.modes:
            if base_mode == "spatial_crdt_full":
                continue
            paired[f"spatial_crdt_full_vs_{base_mode}"] = paired_bootstrap_ci(
                all_traces["spatial_crdt_full"], all_traces[base_mode], seed=args.seed
            )

    report = {
        "dataset": args.dataset,
        "schema": args.schema,
        "pose_source": args.pose_source,
        "compact_patch": not args.no_compact_patch,
        "final_include_anchor_image": not args.no_final_anchor_image,
        "dispatch_occlusion_when_disconnected": not args.no_disconnected_occlusion,
        "backend": args.backend,
        "model": args.model,
        "num_samples": len(samples),
        "summary": summary,
        "paired_bootstrap_95ci": paired,
    }
    report_path = out_dir / "summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved evaluation report to {report_path}")


if __name__ == "__main__":
    main()
