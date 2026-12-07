# ContextPollute Dual-Gate Prefix-Cache-Preserving KV Intervention Kit

## 1. Offline Gate Ceiling Check (Zero GPU)

```bash
python3 analyze_contextpollute_gate_ceiling.py \
  results/contextpollute-kv-baseline-20261207/val_qwen4b_decode_only.jsonl \
  results/contextpollute-kv-baseline-20261207/ood600_qwen8b_decode_only_fixed.jsonl
```

## 2. Stage 0 Dual-Gate Probe (1× RTX 4090, ~15–30 min)

Fits 5-fold sample-disjoint OOF probes on `val.jsonl`:
- `DecisionGate` (`CALL` vs `CLARIFY/ANSWER`) to eliminate `ocr` explosion
- `ReceiptGate` (clean vs polluted message span) for Zero-Oracle localization

```bash
CUDA_VISIBLE_DEVICES=0 python3 run_contextpollute_dual_gate_probe.py \
  --data /path/to/Contextpollute/data/val.jsonl \
  --model /path/to/Qwen3-4B \
  --layers 8 12 16 20 24 28 32 \
  --out results/contextpollute_dual_gate_qwen4b
```

## 3. Stage 1 Five-Arm Zero-Oracle Evaluation on `test_ood_600.jsonl`

```bash
CUDA_VISIBLE_DEVICES=0 python3 run_contextpollute_gated_eval.py \
  --data /path/to/Contextpollute/data/test_ood_600.jsonl \
  --model /path/to/Qwen3-4B \
  --bundle results/contextpollute_dual_gate_qwen4b/dual_gate_bundle.pt \
  --repo-root /path/to/Contextpollute \
  --out results/contextpollute_gated_eval_qwen4b/ood600.jsonl
```
