# ContextPollute v15

Qwen3-8B generates tool calls from paired clean and polluted dialogue histories. Seven arms compare greedy vanilla decoding, static D5, a fixed eight-token transition and four semantic-phase interventions. The default evaluation uses BF16, SDPA, no thinking, at most 192 generated tokens, and the archived v4 decision gate. The v2 candidate extends the D3 gate and adds dialogue-level presence detection.

Run the following from the project root with the ContextPollute data, model and historical checkpoints installed.

```bash
K=experiments/contextpollute_v15_clean_gate_and_phase_rope
PY=/home/jingyue/icml2027/.envs/commcp/bin/python
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$PY" "$K/test_v15_kit.py"
"$PY" "$K/audit_alignment.py" --out results/contextpollute_v15_round1_alignment/alignment.json
GPU_IDS=0,1,2,3 bash "$K/launch_v15_4gpu.sh" v15_qwen8b_legacy_d3
GPU_IDS=0 bash "$K/launch_v15_4gpu.sh" fit_d3_v2_qwen8b
GPU_IDS=0,1,2,3 bash "$K/launch_v15_4gpu.sh" v15_qwen8b_d3v2
```

The presence threshold is selected on pooled validation predictions from five seed-grouped folds, with a 10% clean false-trigger target and maximum polluted message F1. Each fold contains multiple seed groups. The fit stores the validation curve and whether any threshold met the target. OOD-600 is used only for reporting. The end-to-end trigger count includes the upstream decision gate.

Each evaluation needs a new output directory. Use `RUN_DIR` to name a run and `V15_CKPT` to override the fitted checkpoint path. The launcher checks every worker's exit status. The summary verifies all expected sample IDs, arms and views before computing the official class-balanced behavior accuracy and the paired micro-accuracy difference. Raw predictions, checkpoints and worker logs remain on the experiment server.
