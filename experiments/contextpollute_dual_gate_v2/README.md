# ContextPollute Dual-Gate v2 Kit (Train-Fit · Domain-Invariant · Soft-V)

Drop-in v2 upgrade for `experiments/contextpollute_dual_gate/`.

## Strict Zero-Leakage Protocol (`train` → `val` → `test_ood_600`)

### 1. Fit Dual-Gate Bundle on `train.jsonl` (Domain-Invariant Features)

```bash
CUDA_VISIBLE_DEVICES=0 python3 run_contextpollute_dual_gate_probe.py \
  --data third_party/Contextpollute/data/train.jsonl \
  --model models/Qwen3-4B \
  --receipt-feature-mode domain_invariant \
  --l2-reg 5.0 --max-samples 1500 \
  --out results/contextpollute_dual_gate_v2_qwen4b
```

### 2. Calibrate `(tau, margin_over_median, max_masked_units)` on Held-Out `val.jsonl`

```bash
CUDA_VISIBLE_DEVICES=0 python3 run_contextpollute_gated_eval.py \
  --data third_party/Contextpollute/data/val.jsonl \
  --model models/Qwen3-4B \
  --bundle results/contextpollute_dual_gate_v2_qwen4b/dual_gate_bundle.pt \
  --calibrate-only \
  --out results/contextpollute_dual_gate_v2_qwen4b/calibrated_threshold.json
```

### 3. Calibrate Soft-V `(start_layer_frac, gamma_suppress)` on Held-Out `val.jsonl`

```bash
CUDA_VISIBLE_DEVICES=0 python3 run_contextpollute_gated_eval.py \
  --data third_party/Contextpollute/data/val.jsonl \
  --model models/Qwen3-4B \
  --bundle results/contextpollute_dual_gate_v2_qwen4b/dual_gate_bundle.pt \
  --repo-root third_party/Contextpollute \
  --receipt-threshold 0.45 --margin-over-median 0.08 --max-masked-units 1 \
  --sweep-soft-v --max-samples 300 \
  --out results/contextpollute_dual_gate_v2_qwen4b/soft_v_val_sweep.jsonl
```

### 4. Freeze & Evaluate on `test_ood_600.jsonl` (Qwen3-4B & Qwen3-8B, supports `--num-shards 4`)

```bash
CUDA_VISIBLE_DEVICES=0 python3 run_contextpollute_gated_eval.py \
  --data third_party/Contextpollute/data/test_ood_600.jsonl \
  --model models/Qwen3-4B \
  --bundle results/contextpollute_dual_gate_v2_qwen4b/dual_gate_bundle.pt \
  --repo-root third_party/Contextpollute \
  --receipt-threshold 0.45 --margin-over-median 0.08 --max-masked-units 1 \
  --start-layer-frac 0.35 --gamma-suppress 0.88 \
  --out results/contextpollute_gated_eval_v2_qwen4b/ood600.jsonl
```
