# Oracle-GT Downstream RoPE 2×2 Ablation

Feeds exact Ground-Truth (GT) polluted message spans directly to one-shot permanent prefill KV rotation (zero training, zero decode-step hacks) to measure the true upper bound and module contribution:

- `vanilla`: unmodified polluted context (lower bound)
- `gt_d5_orig`: Original D5 RoPE (fixed `-4096`, full-band)
- `gt_d5_plus_nyq`: Original D5 + Module #2 (fixed `-4096`, Nyquist low-pass)
- `gt_d5_plus_adapt`: Original D5 + Module #5 (adaptive `-clip(2L, 4096, 16384)`, full-band)
- `gt_d5_nyq_adapt`: Original D5 + Module #2 + Module #5 (adaptive + Nyquist low-pass)
- `oracle_clean`: unmodified clean context (theoretical upper bound)

## Quick Start
```bash
bash experiments/contextpollute_gt_rope_ablation/run_gt_rope_ablation_one.sh qwen8b
bash experiments/contextpollute_gt_rope_ablation/run_gt_rope_ablation_5models.sh
```
