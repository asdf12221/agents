# cosmic_crdt_v1 — Minimal, Zero-Hack CRDT Pilot for COSMIC

Clean 4-file controlled pilot comparing `single_view`, `nl_dialogue`, `board_lww`, and `board_crdt` (plus optional `both_views`) on [COSMIC](https://github.com/ankursikarwar/Cosmic) (`mair-lab/Cosmic`) using a single task-agnostic protocol across all 5 tasks.

## Files
- `board.py`: CRDT Shared Board (`Observations` OR-Set + `Links` monotonic lattice + `Queries` monotonic lattice) and matched `LWWBoard` baseline.
- `protocol.py`: Task-agnostic compact JSON schema (`obs`, `link`, `ask`, `reply`, `retract`) with strict retraction ownership.
- `cosmic_loader.py`: Stratified deterministic loader for `mair-lab/Cosmic` parquet files (`20 × 5 = 100` questions).
- `runner.py`: Controlled 4-group runner supporting `--backend mock` and `--backend vllm` (Qwen3-VL-8B-Instruct on RTX 4090).
- `test_cosmic_crdt.py`: CPU unit tests covering ACI laws, monotonic convergence, ownership guard, LWW vs. CRDT order sensitivity, and end-to-end mock run.

## Quickstart
```bash
# 1. Run CPU unit tests
python3 -m unittest test_cosmic_crdt.py -v

# 2. Download COSMIC dataset (via official repo script or HuggingFace mair-lab/Cosmic)
#    Expected layout: <DATA_DIR>/{anchor_recognition,global_counting,relative_distance,relative_direction,cognitive_mapping}/test-00000.parquet

# 3. Run the 100-question controlled pilot against your local vLLM server
python3 runner.py \
  --data-dir /path/to/Cosmic/data \
  --per-task 20 \
  --seed 42 \
  --backend vllm \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --base-url http://127.0.0.1:8000/v1 \
  --temperature 0.0 \
  --modes single_view nl_dialogue board_lww board_crdt both_views \
  --output-dir outputs/cosmic_pilot_100
```
