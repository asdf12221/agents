# SpatialCRDT v3: Decoupled Geometric Pose (VGGT / GT-Oracle) + Provenance Landmarks + Abstention-Safe Audit

Built directly from the v2 empirical finding on MaRiO 200 & Rendered-GT 40 (where VLM self-reported camera yaw had **90° MAE**, causing forced frame closure to drop accuracy from `37.0%` to `33.0%`).

## Key v3 Upgrades
1. **Decoupled Pluggable Pose Estimator (`spatial_crdt/pose_estimator.py`)**:
   - `--pose-source gt_oracle`: Exact ground-truth extrinsics upper bound on `rendered_gt`.
   - `--pose-source vggt`: Integrates [`facebook/VGGT-1B`](https://github.com/facebookresearch/vggt) (CVPR 2025 Best Paper) to estimate multi-camera extrinsics in <1s on 1 GPU, with `--pose-cache` JSON reuse across all modes.
   - `--pose-source none`: Keeps uncalibrated frames explicitly disconnected (`DISCONNECTED_ABSTAIN`) rather than forcing VLM yaw guesses.
2. **Abstention-Safe 4-State Audit (`spatial_crdt/geo_tests.py`)**:
   - `PASSED` / `DISCONNECTED_ABSTAIN` / `INSUFFICIENT_EVIDENCE` / `FAILED_CONFLICT`.
   - Repair loop ONLY triggers on `FAILED_CONFLICT` or `INSUFFICIENT_EVIDENCE`, never on `DISCONNECTED_ABSTAIN`.
   - Scopes `closer_than` depth checks per `frame_id` (fixing cross-frame depth false positives).
3. **Provenance-Tagged Shared Landmark Matcher (`spatial_crdt/landmark_matcher.py`)**:
   - Deterministically links cross-agent color+noun landmarks (with color-conflict guard) and reports exact `gt_entity_coverage` across all GT objects (fixing v2's `40/160` blue-table-only coverage).

## Quickstart (Strictly `<= 4` RTX 4090 GPUs)

### 1. Run v3 Unit Tests (CPU, < 1s)
```bash
python3 -m unittest discover -s tests -v
```

### 2. Step A — Measure Exact Upper Bound on Rendered-GT 40 (`--pose-source gt_oracle`)
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 TP_SIZE=2 MODEL=Qwen/Qwen3-VL-8B-Instruct \
  bash scripts/launch_4gpu_vllm.sh \
  --dataset rendered_gt --data-path data/rendered_gt_40/rendered_gt_bench.jsonl \
  --schema discrete_bearing --pose-source gt_oracle --num-samples 40 \
  --output-dir outputs/v3_render40_gt_oracle
```

### 3. Step B — Install VGGT-1B & Run Real Geometric Pose Estimation (`--pose-source vggt`)
```bash
git clone https://github.com/facebookresearch/vggt.git
pip install -e vggt

# Rendered-GT 40 with VGGT-1B (caches poses once to JSON!)
CUDA_VISIBLE_DEVICES=0,1,2,3 TP_SIZE=2 MODEL=Qwen/Qwen3-VL-8B-Instruct \
  bash scripts/launch_4gpu_vllm.sh \
  --dataset rendered_gt --data-path data/rendered_gt_40/rendered_gt_bench.jsonl \
  --schema discrete_bearing --pose-source vggt --vggt-device cuda:3 \
  --pose-cache outputs/vggt_cache_render40.json --num-samples 40 \
  --output-dir outputs/v3_render40_vggt

# MaRiO 200 with VGGT-1B + Abstention-Safe Audit
CUDA_VISIBLE_DEVICES=0,1,2,3 TP_SIZE=2 MODEL=Qwen/Qwen3-VL-8B-Instruct \
  bash scripts/launch_4gpu_vllm.sh \
  --dataset mario --data-path /path/to/mario_200.jsonl --image-root /path/to/mario_images \
  --schema discrete_bearing --pose-source vggt --vggt-device cuda:3 \
  --pose-cache outputs/vggt_cache_mario200.json --num-samples 200 \
  --output-dir outputs/v3_mario200_vggt
```
