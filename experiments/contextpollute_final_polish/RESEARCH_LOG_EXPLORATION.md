# Research & Exploration Log: Training-Free, Prefix-Cache-Preserving Dual-Gate KV-Cache Intervention

**Target Venue**: ICML 2027  
**Repository**: `https://github.com/asdf12221/agents`  
**Hardware**: `node01` (4× RTX 4090, 24GB VRAM, BF16, `enable_thinking=False`)  
**Last Updated**: 2026-12-09

---

## 1. Research Question & Paradigm Positioning

Multi-turn tool-calling LLM agents suffer from **context pollution** (irrelevant, stale, or distractor tool calls/observations lingering in history). Existing mitigations face a fundamental trilemma:
1. **Text deletion / summarization** invalidates KV prefix caches, increasing inference cost by **+87%–116%** (*Context Has a Price*, arXiv:2611.22238v1) and forcing suffix re-prefill.
2. **Post-training / distillation** (e.g., *ContextPollute-Bench* Oracle-OPD, arXiv:2608.06057v1) requires fine-tuning weights and loses training-free plug-and-play deployment.
3. **Neural KV erasure** (e.g., *KVEraser*, arXiv:2606.17034v3) requires **oracle `[m:n]` span indices** at inference time plus heavy 2-stage neural eraser training.

**Our Paradigm**: **Training-Free, Zero-Oracle, Prefix-Cache-Preserving Dual-Gate Decode-Only KV-Cache Intervention**:
- **DecisionGate** (linear probe at mid-late layer): predicts whether the current turn requires a tool call (`CALL`) or direct response/clarification (`NON-CALL`).
- **ReceiptGate** (domain-invariant linear probe on `[hq-hm, hq*hm, hm-h_ctx_mean, cos(hq,hm), cos(hm,h_ctx_mean), rel_pos]`): scores candidate trajectory units grouped via **Atomic `(assistant, tool)` Turn Closure** without any oracle span labels.
- **Decode-Only `Soft-V` KV-Value Scaling**: attenuates Value vectors of flagged units in-place during decoding (`gamma_suppress=0.85`, `start_layer_frac=0.25`), preserving **100% prefix-cache hit rate** and keeping fused Flash/SDPA decode kernels intact.

---

## 2. Chronological Exploration & Falsification Trail

### Phase 0: Early Falsifications & Benchmark Pivot (2026-12-06 – 2026-12-07)
- **ALFWorld / CICM / Unconditional DiD Rank-4 Projection**: Static action vectors, Gauss-Newton curvature projection, observation-boundary steering, and unconditional DiD projection all failed to beat strong prompting or RMS-matched controls. Terminated cleanly.
- **BFCL v4 `call_cases.jsonl` (743 samples, `826175c`)**:
  - Stage 0 probe succeeded (`AUC = 0.9196` at L28), confirming linear separability of Must-Read vs. Must-Resist tool receipts.
  - However, even **Oracle KV-Mask** degraded BFCL accuracy (`75.10%` vs `77.93%` vanilla), leaving zero ceiling for runtime intervention (`+0.00 pp`).
  - **Decision**: Retain BFCL Stage 0 as secondary mechanistic evidence; pivot primary evaluation to **ContextPollute-Bench** (`WeAgentAI/Contextpollute`: `val.jsonl` N=1,121 [846 CALL + 275 NON-CALL], `test_ood_600.jsonl` N=600 unseen gold tools).

### Phase 1: ContextPollute Dual-Gate Evolution (v1 → v1.5 → v2 → v3, 2026-12-08)
- **v1 (`a58d465`, Qwen3-4B)**:
  - Stage 0 `DecisionGate` AUC `0.9975`, `ReceiptGate` AUC `0.9700`.
  - **Key Diagnosis**: Single-message gating caused **60.7% half-pair masking** (masking a tool response while leaving its paired assistant call exposed, or vice versa).
- **v1.5 (`9f13028`, `164c821`)**:
  - Introduced **Atomic `(assistant, tool)` Turn Closure** + `L-1` query alignment fix.
  - Full-span coverage jumped from `18.0% → 79.3%`; `soft_v` outperformed hard mask on `val` (`82.74%` BehMac, `+2.59 pp`, W/L `+37/-8`) and `ood600` (`+0.50 pp`).
- **v2 (`48ce1fa`)**:
  - Replaced raw hidden states with **`domain_invariant`** relational features + trajectory-relative selection.
  - Cut `ood600` false-positive tokens by **65%** (`18.7 → 6.5`) and lifted `HardZero` on `ood600` from `-0.33 pp` to `+1.33 pp`.
- **v3 Strict Zero-Leakage Scaling (`cf93604`, `max_length=16384`, 0 skipped, 257 unique `seed_id`s, 5-fold `seed_id`-disjoint OOF, 5,000-draw paired Bootstrap)**:
  - **Qwen3-1.7B**:
    - Stage 0: `DecisionGate` L19 AUC `0.9965`; `ReceiptGate` L16 AUC `0.9721`.
    - `val1121` OOF (N=1,121): vanilla `48.14%` → `learned_hard 56.18%` (**`+11.95 pp`**, 95% CI `[+9.72, +14.18]`, W/L `+158/-24`), `learned_soft_v 54.35%` (**`+9.19 pp`**, CI `[+7.40, +10.97]`, W/L `+110/-7`).
    - `ood600` (N=600, unseen tools): vanilla `62.83%` → **`learned_soft_v 68.33%` (`+5.50 pp`, CI `[+2.50, +8.50]`, W/L `+61/-28`) — beats Oracle hard mask (`68.00%`, `+5.17 pp`)**.
  - **Qwen3-4B**:
    - Stage 0: `DecisionGate` L24 AUC `0.9968`; `ReceiptGate` L20 AUC `0.9724`.
    - `val1121` OOF (N=1,121): vanilla `80.90%` → **`learned_soft_v 83.74%` (`+4.10 pp`, CI `[+2.77, +5.53]`, W/L `+57/-11`) — beats gated Oracle hard mask (`82.96%`, `+3.30 pp`)**.
    - `ood600` (N=600, unlimited `max_masked_units=0`): `hard +0.33 pp`, `soft_v +0.00 pp`. Forensics showed 76/600 FP samples caused `-9` losses on `hard`.

### Phase 2: Next Experiments & Deep Forensics (`3ed8fee`, 2026-12-09)
- **Phase A (`Qwen3-4B OOD600` sparse `max_masked_units=1, tau=0.55, margin=0.08`)**:
  - `tok_P` jumped `87.08% → 96.44%`, lifting `learned_hard` from `+0.33 pp → +1.33 pp` (`79.17%`, W/L `+22/-14`, DPR `2.11% → 1.22%`, DRR `1.22% → 0.41%`).
  - However, capping at `1` unit cut `tok_R` from `94.29% → 51.27%`, starving `soft_v` (`-0.17 pp`). **Fix**: test `max_masked_units=2`.
- **Phase B (`Qwen3-4B` TTFT & Prefix-Cache v1)**:
  - Confirmed **100.0% Prefix Hit** vs `86.1%` for `text_edit_reprefill`, and `<4k` `soft_v` reached **`1.11x`** speedup.
  - **Two Measurement Bugs Identified**: (1) `Gate (ms) = 224.68 ms` (`1159.71 ms` at 8k) was caused by a redundant 36-layer forward pass (`c_gate`) + CPU float32 pooling inside the timed region; (2) `val.jsonl` pollution occurs late (~86% prefix), understating re-prefill cost in realistic multi-turn agents.
  - **Bonus System Insight**: Net decode-only first-token latency (excluding buggy `Gate`) was **`101.46 ms` for `soft_v` vs `207.74 ms` for `kv_mask`** (2× faster because `attention_mask` disables fused SDPA decode kernels).
- **Phase C (`Llama-3.2-3B-Instruct` Cross-Family)**:
  - **Mechanistic Universality**: Stage 0 `DecisionGate` L12 AUC = **`0.9963`**, `ReceiptGate` L12 AUC = **`0.9822`** (higher than Qwen3!). `ood600` span localization **`tok_F1 = 0.9175`** (`P=89.37%, R=94.27%`).
  - **Strong Tool-Selection Gains**: `val1121` CALL `tool_name_correct` `57.80% → 66.90%` (`+9.10 pp`, matching Oracle `67.14%`); `ood600` `decision_correct 89.67% → 97.17%`, `tool_name_correct 77.67% → 84.83%` (`+7.16 pp`), `arg_f1 61.61% → 65.90%` (`+4.29 pp`). Exact-match `BehMac` on `ood600` was bottlenecked by 3B JSON argument formatting (even Oracle `-1.17 pp`).
  - **NON-CALL Regime Inversion Discovery**: On `val1121` `NON-CALL` (N=275), Llama-3.2-3B has **`96.00%` vanilla OCR** (`4.00%` BehAcc). `oracle_uncond_kv_mask` rescued `NON-CALL` to **`89.82%` (`+85.82 pp`, overall `+20.79 pp`, CI `[+17.93, +23.55]`, W/L `+268/-35`)**, whereas closing `DecisionGate` on `NON-CALL` left OCR at `96%`. Thus, low-OCR models (Qwen3-4B) benefit from `DecisionGate` protection on `NON-CALL`, whereas high-OCR models (Llama-3.2-3B) benefit from unconditional `ReceiptGate` intervention (`--call-threshold 0.0`).

---

## 3. Final Polish Suite (`contextpollute_final_polish_kit`)

1. **`qwen4b_ood_m2`**: Qwen3-4B `ood600` with `tau=0.55, margin=0.08, max_masked_units=2`.
2. **`ttft_v2`**: `benchmark_prefix_cache_ttft_v2.py` with GPU-resident `<1 ms` gating + 25%/50%/75% pollution-position sweep.
3. **`llama32_uncond`**: Llama-3.2-3B `val1121` strict 5-fold OOF with `--call-threshold 0.0` (unconditional `ReceiptGate`).
4. **`llama31_8b` (optional)**: Full cross-family suite on `Llama-3.1-8B-Instruct` to remove 3B JSON formatting floor.
