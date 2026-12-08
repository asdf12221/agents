# ContextPollute Dual-Gate v3 Kit (16k Context · Strict 5-Fold OOF · Qwen3-1.7B/4B/8B Scaling)

## What's New in v3
1. **`--max-length 16384` default**: Recovers the ~438 long-context trajectories dropped at 6144 (+64% training data from `val.jsonl`).
2. **Strict `seed_id`-grouped 5-fold OOF (`dual_gate_oof_bundles.pt`)**: Zero source-trajectory leakage on `val.jsonl` (`N=1,121`, including `OCR` & `BTA`), making `val1121_oof` a strictly held-out reportable evaluation.
3. **Auto layer selection**: Omit `--layers` to auto-select 7 depth-matched layers for `Qwen3-1.7B` (28L), `Qwen3-4B` (36L), or `Qwen3-8B` (36L).
4. **Built-in 5,000-draw paired Bootstrap 95% CI** in `summarize_gated_eval()`.

## One-Click 4× RTX 4090 Scaling Run

```bash
# 1. Qwen3-1.7B (high pollution flip rate ~32%, fast ~20 min total on 4x4090)
MODEL=models/Qwen3-1.7B TAG=qwen1.7b bash launch_qwen_scaling_4gpu.sh

# 2. Qwen3-4B (with full 16k val + strict 5-fold OOF val1121 + OOD600)
MODEL=models/Qwen3-4B   TAG=qwen4b   bash launch_qwen_scaling_4gpu.sh
```
