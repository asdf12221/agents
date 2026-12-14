# HistoFlow v1 — Trust-Conditioned Flow Matching for Context Pollution Detection & Localization

First runnable MVP adapting **Flow-CAD** (arXiv:2611.16184), **Conditional TCCM** (NeurIPS 2025), and **Counterfactual Replacement Localization** to `ContextPollute-Bench`.

## Handling the "No Public Training Set" Constraint (Zero Leakage)

Because `ContextPollute-Bench` only releases `val.jsonl` and `test_ood_600.jsonl`:
1. **`seed_id`-Clustered 80/20 Split of `val.jsonl`**:
   - **`fit_clean` (80% seeds)**: Uses **only** `original_context` (pure one-class normal trajectories, zero pollution labels). Optionally pass `--extra-clean-jsonl` to merge any external clean multi-turn tool traces (e.g., BFCL / APIGen clean histories) into `fit_clean`.
   - **`calib_val` (20% seeds)**: Used strictly to calibrate Conformal p-values and target-FPR thresholds on held-out clean events.
2. **Blind OOD Test (`test_ood_600.jsonl`)**: Never touched during PCA fitting, Flow-CAD training, or Conformal calibration.
3. **Eval-Only Diff Aligner**: `align_polluted_event_labels` aligns `original_context` vs. `polluted_context` strictly at evaluation time to compute event-level AUROC/AUPRC/Localization Hit@K.

## Quick Start

Unzip into `experiments/contextpollute_histoflow_v1/` inside your `agents` repo, then run:

```bash
# 1. CPU self-test (~3s)
python3 experiments/contextpollute_histoflow_v1/test_histoflow_cpu.py

# 2. Full lightweight + Qwen3-8B hidden-state evaluation on ContextPollute
bash experiments/contextpollute_histoflow_v1/run_histoflow_v1_qwen8b.sh
```
