"""Read frozen image-only VGGT diagnostics and calibrate the evaluation denominators."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from itertools import combinations
from pathlib import Path
import math
import statistics
import sys


def validate_rgb(sample, record):
    files = [a.image_paths[0] for a in sample.agents]
    if record["sample_id"] != sample.sample_id or record["image_sha256"] != [
        sha256(Path(p).read_bytes()).hexdigest() for p in files
    ]:
        raise ValueError(f"VGGT record does not match the evaluated RGB: {sample.sample_id}")


def cached_edges(sample, record, source):
    from spatial_crdt.crdt_state import FrameEdge
    from spatial_crdt.pose_estimator import opencv_extri_to_relative_se2
    import numpy as np

    ext = np.asarray(record["extrinsics"], dtype=float)
    if ext.shape != (len(sample.agents), 3, 4) or not np.isfinite(ext).all():
        raise ValueError(f"Invalid VGGT extrinsics: {sample.sample_id}")
    checks = {(c["source"] - 1, c["target"] - 1): c for c in record["pair_checks"]}
    result = []
    for i, j in combinations(range(len(ext)), 2):
        check = checks[i, j]
        if source == "vggt_gated" and not (check["stable"] and check["supported"]):
            continue
        # Both runs use the same extrinsics. All-pairs gated can retain peer-peer support.
        if source == "vggt_raw" and i != 0:
            continue
        tf = opencv_extri_to_relative_se2(ext[i, :, :3], ext[i, :, 3], ext[j, :, :3], ext[j, :, 3])
        a, b = sample.agents[i].agent_id, sample.agents[j].agent_id
        result.append(FrameEdge(f"{source}:{b}->{a}", source, b, a, tf, 1.0, "vggt_geometry"))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--pose-dir", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.source))
    from spatial_crdt.crdt_state import SpatialCRDTState, normalize_angle_deg
    from spatial_crdt.datasets import load_mario_jsonl
    from spatial_crdt.pose_estimator import GTOraclePoseEstimator
    samples = load_mario_jsonl(str(args.manifest), dataset_name=args.dataset)
    details = []
    for sample in samples:
        record = json.loads((args.pose_dir / f"{sample.sample_id}.json").read_bytes())
        validate_rgb(sample, record)
        row = dict(sample_id=sample.sample_id, views=len(sample.agents), elapsed_s=record["elapsed_s"],
                   peak_cuda_reserved_gib=record["peak_cuda_reserved_gib"], pair_checks=record["pair_checks"])
        canon = sample.agents[0].agent_id
        gt = {e.src_frame: e.transform for e in GTOraclePoseEstimator().estimate_edges(sample)}
        for source in ("none", "identity", "vggt_raw", "vggt_gated"):
            st = SpatialCRDTState(sample.sample_id, canon)
            if source.startswith("vggt"):
                for edge in cached_edges(sample, record, source):
                    st.add_frame_edge(edge)
            pred = st.compute_canonical_frame_transforms()
            if source == "identity":
                pred = {a.agent_id: pred[canon] for a in sample.agents}
            pred.pop(canon)
            comparisons = []
            # RGB pose is scale-ambiguous. Fit one positive scale per scene only for diagnosis.
            paired = [(a, pred[a], g) for a, g in gt.items() if a in pred]
            pp = sum(t.tx*t.tx + t.ty*t.ty for _, t, _ in paired)
            scale = max(0, sum(t.tx*g.tx + t.ty*g.ty for _, t, g in paired) / pp) if pp > 1e-12 else None
            for a, t, g in paired:
                yaw = abs(normalize_angle_deg(t.yaw_deg - g.yaw_deg))
                ang = (abs(normalize_angle_deg(math.degrees(math.atan2(t.ty, t.tx) - math.atan2(g.ty, g.tx))))
                       if math.hypot(t.tx, t.ty) > 1e-6 and math.hypot(g.tx, g.ty) > 1e-6 else None)
                aligned = math.hypot(scale*t.tx-g.tx, scale*t.ty-g.ty) if scale is not None else None
                comparisons.append(dict(agent=a, yaw_abs_deg=yaw, translation_direction_deg=ang,
                                        scale_aligned_xy_error_m=aligned))
            row[source] = dict(connected_peers=len(pred), peers=sorted(pred), comparisons=comparisons)
        details.append(row)
    out = dict(samples=len(details), expected_peers=sum(r["views"]-1 for r in details), sources={},
               median_vggt_diagnostic_seconds=statistics.median(r["elapsed_s"] for r in details),
               peak_cuda_reserved_gib=max(r["peak_cuda_reserved_gib"] for r in details),
               pair_checks=dict(Counter(k for r in details for c in r["pair_checks"]
                                        for k, yes in [("total", True), ("stable", c["stable"]),
                                                       ("supported", c["supported"]),
                                                       ("stable_and_supported", c["stable"] and c["supported"])]
                                        if yes)), details=details)
    for source in ("none", "identity", "vggt_raw", "vggt_gated"):
        values = [c for r in details for c in r[source]["comparisons"]]
        stats = dict(connected_peers=sum(r[source]["connected_peers"] for r in details),
                     all_peers_connected=sum(r[source]["connected_peers"] == r["views"]-1 for r in details))
        for k in ("yaw_abs_deg", "translation_direction_deg", "scale_aligned_xy_error_m"):
            x = [v[k] for v in values if v[k] is not None]
            stats[k] = {"n": len(x), "mean": statistics.mean(x) if x else None,
                        "rmse": math.sqrt(statistics.mean(y*y for y in x)) if x else None}
        out["sources"][source] = stats
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
