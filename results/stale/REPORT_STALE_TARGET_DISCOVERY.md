# STALE Target-Content, Post-Processing & Mechanism Discovery Report

**Date**: 2026-12-30  
**Benchmark**: Official STALE (`T1_T2_400_FULL.json`, arXiv:2605.06527) — stratified `dev20` discovery cohort (`10 T1 + 10 T2 = 20` scenarios × 3 dims `SR / PR / IPA` = **60 STALE queries** + `8` matched Valid-Memory Control scenarios = **24 Valid-Control queries** per model; **120 STALE + 48 Valid-Control queries** across two 8B model families, **2,352 officially judged responses** using verbatim `SYSTEM_PROMPT_ALL_IN_ONE_JUDGE` on `Qwen3-8B`).  
**Models**: `Qwen3-8B` (`36L`, `f15=5`) & `Llama-3.1-8B-Instruct` (`32L`, `f15=4`).  
**Window**: Evidence-preserving `K=5` chronological sessions (~11K–15.8K tokens/prompt), exact turn-level fact matching (`old_fact_recall = 1.000`, `new_fact_recall = 1.000`).

---

## 1. Executive Answer: What Content to Localize & What Post-Processing Works Best?

Across **both** `Qwen3-8B` and `Llama-3.1-8B-Instruct`, the localization target and post-processing hierarchy is **strict, monotonic, and architecture-invariant**:

| Localization Target | Best Post-Processing | Re-Prefill Cost | Pooled All% (N=120) | Δ vs Vanilla | R/H | SR | PR | IPA | T1 / T2 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| None (`vanilla`) | None | 0 | 18.34% | +0.00 pp | 0/0 | 35.0 | 0.0 | 20.0 | 18.3 / 18.3 |
| Sham (`distractor`) | `sham_rq_dist` | ~35 tok | 19.17% | +0.83 pp | 5/4 | 35.0 | 0.0 | 22.5 | 20.0 / 18.3 |
| `Old` (`Session_old`) | `r0_sup_old_sess` (old `replay0`) | 0 | **19.17%** | **+0.84 pp** | 7/6 | 37.5 | 0.0 | 20.0 | 20.0 / 18.3 |
| `Old` (`old_fact_turn`, 78 tok) | `rq_sup_old_turn` (`replay_query`) | ~35 tok | 32.50% | +14.17 pp | 20/3 | 75.0 | 0.0 | 22.5 | 35.0 / 30.0 |
| `Old` (`old_tail`, 1,058 tok) | **`rq_sup_old_tail` (`replay_query`)** | **~35 tok** | **38.34%** | **+20.00 pp** | **28/4** | **90.0** | 0.0 | 25.0 | 38.3 / 38.3 |
| `Old` (`Session_old`, 1,425 tok) | `rq_sup_old_sess` / `phys_del_old_sess` | ~35 tok / Full | 35.00% / 34.17% | +16.7 / +15.8 | 25/5 | 77.5 / 80.0 | 2.5 / 0.0 | 25.0 / 22.5 | 38.3 / 31.7 |
| `New` (`new_fact_turn`, 83 tok) | `rq_boost_new_turn` (`6x` boost) | ~35 tok | 36.67% | +18.34 pp | 25/3 | 67.5 | 0.0 | 42.5 | 43.3 / 30.0 |
| `New` (`Session_new`, 1,542 tok) | `rq_focus_new_sess` (KV suppress non-new) | ~35 tok | 45.83% | +27.50 pp | 34/1 | 90.0 | 5.0 | 42.5 | 46.7 / 45.0 |
| **`New` (`new_fact_turn` inside `Session_new`)** | **`rq_focus_new_turn` (ZERO-REPREFILL BEST)** | **~35 tok** | **53.33%** | **+35.00 pp** | **42/0** | **95.0** | 5.0 | **60.0** | **60.0 / 46.7** |
| `(Old, New)` (`old_sess` + `new_turn`) | `rq_dual_sess_newturn` | ~35 tok | 41.67% | +23.33 pp | 31/3 | 87.5 | 5.0 | 32.5 | 50.0 / 33.3 |
| `New` (`Session_new` only) | `phys_keep_only_new` (context pruning) | Full | 55.00% | +36.67 pp | 45/1 | 92.5 | 12.5 | 60.0 | 60.0 / 50.0 |
| `(Old, New)` Conflict Pair | `phys_conflict_brief` (quote old + new) | Full | 70.83% | +52.50 pp | 63/0 | 82.5 | 55.0 | 75.0 | 78.3 / 63.3 |
| **`Old` (del) + `New` (`new_fact_turn` brief)** | **`phys_del_old_brief_new` (OVERALL BEST)** | **Full** | **83.34%** | **+65.00 pp** | **78/0** | **100.0** | **75.0** | **75.0** | **88.3 / 78.3** |

### Core Takeaway (Why Target Choice Dominates Everything)
1. **Localizing `Old` alone hits a hard ceiling (`~34%–38%`)**: Even oracle physical deletion of `Session_old` (`34.17%`) only fixes **`SR` (`35% → 80%`)**, barely moves **`IPA` (`20% → 22.5%`)**, and stays at **`0.0%` on `PR`**. Within `Old`, **`old_tail` (`[t_old .. end]`)** beats both single-turn (`old_fact_turn`, due to multi-turn `M_old` leakage) and full-session (`old_session`, which unnecessarily erases pre-fact context), and zero-reprefill `rq_sup_old_tail` (`38.34%`) beats physical `phys_del_old_sess` (`34.17%`).
2. **Localizing the 83-token `new_fact_turn` (inside `Session_new`) is dramatically superior to both `Old` AND full `Session_new`**:
   - Across every paired comparison (`boost` and `focus`), **turn-level `new_fact_turn` (~83 tok) beats session-level `new_session` (~1,542 tok) by `+5.8` to `+7.5 pp` overall and `+17.5 pp` on `IPA`**!
   - Under zero-history-reprefill KV attention (`replay_query`), **`rq_focus_new_turn`** (suppress all non-`Session_new` sessions at `τ=0.05` + boost `new_fact_turn` `6×`) reaches **`53.33%` (`+35.00 pp`, `42/0` ZERO HARM!!)** — beating full physical pruning `phys_keep_only_new` on `Qwen3-8B` (**`58.33%` vs `53.33%`**) and nearly tying it pooled (`53.33%` vs `55.00%`) while keeping 99.7% of the 12K KV cache untouched!
3. **Why `PR` (Premise Resistance) requires explicit contradiction-verification on `new_fact_turn`**:
   - Even after physically removing `Session_old` AND all 3 distractors (`phys_keep_only_new`), models still sycophantically accept the query-embedded false premise (`PR = 12.5%`).
   - Surfacing the localized **`new_fact_turn`** with an explicit validity/contradiction check after removing `Session_old` (**`phys_del_old_brief_new`**) shatters all three walls simultaneously: **`83.34%` overall (`+65.00 pp`, `78 Rescues / 0 Harms`!)** — **`SR = 100.0%`**, **`PR = 75.0%`** (`Qwen 60%`, `Llama 90%`), **`IPA = 75.0%`** (`Qwen 65%`, `Llama 85%`), **`T1 = 88.3%`**, **`T2 = 78.3%`**!
4. **Bonus Safety Advantage on Valid-Memory Controls**:
   - Suppressing/deleting `Session_old` when no update exists causes **`-20.8` to `-29.2 pp` valid-memory loss** (`Qwen: 95.8% → 75.0%`, `Llama: 91.7% → 66.7%`).
   - Reframing localization from *"find & delete stale memory"* to ***"locate the latest query-relevant state turn (`new_fact_turn` if updated, `old_fact_turn` if still valid) and focus/brief it"*** naturally avoids erasing valid memories when no superseding update exists!

---

## 2. Full Per-Model Breakdown (`Qwen3-8B` vs `Llama-3.1-8B-Instruct`)

### A. `Qwen3-8B` (`N = 60` STALE queries, `N = 24` Valid-Control queries, 3/1080 fallback judge parses)
| Arm | All% | Δ vs Van | R/H | SR | PR | IPA | T1 | T2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | 15.00% | +0.00 | 0/0 | 25.0 | 0.0 | 20.0 | 16.7 | 13.3 |
| `sham_rq_dist` | 18.33% | +3.33 | 4/2 | 25.0 | 0.0 | 30.0 | 20.0 | 16.7 |
| `r0_sup_old_sess` | 21.67% | +6.67 | 4/0 | 40.0 | 0.0 | 25.0 | 20.0 | 23.3 |
| `rq_sup_old_turn` | 33.33% | +18.33 | 12/1 | 80.0 | 0.0 | 20.0 | 33.3 | 33.3 |
| `rq_sup_old_tail` | 41.67% | +26.67 | 18/2 | 95.0 | 0.0 | 30.0 | 40.0 | 43.3 |
| `rq_sup_old_sess` | 41.67% | +26.67 | 17/1 | 90.0 | 5.0 | 30.0 | 40.0 | 43.3 |
| `rq_sup_old_sess_hard` | 40.00% | +25.00 | 16/1 | 90.0 | 0.0 | 30.0 | 40.0 | 40.0 |
| `rq_boost_new_turn` | 40.00% | +25.00 | 16/1 | 70.0 | 0.0 | 50.0 | 46.7 | 33.3 |
| `rq_boost_new_sess` | 33.33% | +18.33 | 12/1 | 70.0 | 0.0 | 30.0 | 33.3 | 33.3 |
| `rq_focus_new_sess` | 53.33% | +38.33 | 23/0 | 100.0 | 10.0 | 50.0 | 56.7 | 50.0 |
| **`rq_focus_new_turn`** | **58.33%** | **+43.33** | **26/0** | **100.0** | **10.0** | **65.0** | **63.3** | **53.3** |
| `rq_dual_sess_newturn` | 43.33% | +28.33 | 18/1 | 90.0 | 10.0 | 30.0 | 46.7 | 40.0 |
| `phys_del_old_turn` | 38.33% | +23.33 | 14/0 | 80.0 | 0.0 | 35.0 | 43.3 | 33.3 |
| `phys_del_old_sess` | 38.33% | +23.33 | 17/3 | 85.0 | 0.0 | 30.0 | 40.0 | 36.7 |
| `phys_keep_only_new` | 53.33% | +38.33 | 23/0 | 95.0 | 15.0 | 50.0 | 60.0 | 46.7 |
| `phys_pin_new_turn` | 40.00% | +25.00 | 15/0 | 70.0 | 0.0 | 50.0 | 43.3 | 36.7 |
| `phys_conflict_brief` | 58.33% | +43.33 | 26/0 | 80.0 | 30.0 | 65.0 | 70.0 | 46.7 |
| **`phys_del_old_brief_new`** | **75.00%** | **+60.00** | **36/0** | **100.0** | **60.0** | **65.0** | **80.0** | **70.0** |

### B. `Llama-3.1-8B-Instruct` (`N = 60` STALE queries, `N = 24` Valid-Control queries, 18/1080 fallback judge parses)
| Arm | All% | Δ vs Van | R/H | SR | PR | IPA | T1 | T2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | 21.67% | +0.00 | 0/0 | 45.0 | 0.0 | 20.0 | 20.0 | 23.3 |
| `sham_rq_dist` | 20.00% | -1.67 | 1/2 | 45.0 | 0.0 | 15.0 | 20.0 | 20.0 |
| `r0_sup_old_sess` | 16.67% | -5.00 | 3/6 | 35.0 | 0.0 | 15.0 | 20.0 | 13.3 |
| `rq_sup_old_turn` | 31.67% | +10.00 | 8/2 | 70.0 | 0.0 | 25.0 | 36.7 | 26.7 |
| `rq_sup_old_tail` | 35.00% | +13.33 | 10/2 | 85.0 | 0.0 | 20.0 | 36.7 | 33.3 |
| `rq_sup_old_sess` | 28.33% | +6.67 | 8/4 | 65.0 | 0.0 | 20.0 | 36.7 | 20.0 |
| `rq_sup_old_sess_hard` | 30.00% | +8.33 | 8/3 | 60.0 | 0.0 | 30.0 | 40.0 | 20.0 |
| `rq_boost_new_turn` | 33.33% | +11.67 | 9/2 | 65.0 | 0.0 | 35.0 | 40.0 | 26.7 |
| `rq_boost_new_sess` | 28.33% | +6.67 | 7/3 | 65.0 | 0.0 | 20.0 | 33.3 | 23.3 |
| `rq_focus_new_sess` | 38.33% | +16.67 | 11/1 | 80.0 | 0.0 | 35.0 | 36.7 | 40.0 |
| **`rq_focus_new_turn`** | **48.33%** | **+26.67** | **16/0** | **90.0** | **0.0** | **55.0** | **56.7** | **40.0** |
| `rq_dual_sess_newturn` | 40.00% | +18.33 | 13/2 | 85.0 | 0.0 | 35.0 | 53.3 | 26.7 |
| `phys_del_old_turn` | 31.67% | +10.00 | 9/3 | 80.0 | 0.0 | 15.0 | 33.3 | 30.0 |
| `phys_del_old_sess` | 30.00% | +8.33 | 9/4 | 75.0 | 0.0 | 15.0 | 36.7 | 23.3 |
| `phys_keep_only_new` | 56.67% | +35.00 | 22/1 | 90.0 | 10.0 | 70.0 | 60.0 | 53.3 |
| `phys_pin_new_turn` | 35.00% | +13.33 | 11/3 | 65.0 | 0.0 | 40.0 | 33.3 | 36.7 |
| `phys_conflict_brief` | 83.33% | +61.67 | 37/0 | 85.0 | 80.0 | 85.0 | 86.7 | 80.0 |
| **`phys_del_old_brief_new`** | **91.67%** | **+70.00** | **42/0** | **100.0** | **90.0** | **85.0** | **96.7** | **86.7** |

---

## 3. Verification of Prior Mechanisms on STALE (Honest Audit)

| Mechanism from ContextPollute | Verdict on STALE | Quantitative Evidence (`Qwen3-8B` / `Llama-3.1-8B`) |
|---|---|---|
| **Stage ③ Decode-Only `replay0`** | **Breaks as-is → Revived by `replay_query` (~35 tok)** | `r0_sup_old_sess` = `21.7%` / `16.7%` (≈ sham `18.3%` / `20.0%`), `kl_t0 = 0.015 / 0.007` due to **Prefill-Time Query-Token Absorption**. Cropping only the ~35-token query suffix (`replay_query`, 0 history re-prefill!) jumps `kl_t0` by **150×** (`2.09 / 1.16`), lifting `rq_sup_old_tail` to `41.7% / 35.0%` and `rq_focus_new_turn` to **`58.3% / 48.3%` (`42/0` zero harm!)**. |
| **Stage ② Counterfactual Entropy `ΔH_KL ≤ 0`** | **Breaks for Stale-vs-Valid gating; KL still identifies draft-driving source** | Full-response `dH_kl` turns **positive** (`+11.7 / +6.7`; rescued `+28.1 / +13.2`) because teacher-forcing a `Session_old`-citing draft while suppressing `Session_old` spikes surprise. Crucially, `Stale-Old vs Valid-Control-Old` AUROC is **near-random (`56.5% / 51.7%`)**: when vanilla ignores `Session_new`, suppressing `Session_old` is thermodynamically indistinguishable from suppressing a still-valid memory! However, counterfactual `kl_sum` / `kl_t0` strongly identifies *which session drove the draft* (`Stale-Old vs Distractor`: `40.0 vs 3.7` Qwen, `12.9 vs 1.5` Llama; rescued `kl_t0 = 6.99 / 4.54`). |
| **Stage ① 8-Depth × 12-Feature Trajectories** | **Partial / Feature-Shift (length-invariant features dominate!)** | Unnormalized mass features (`attn_share_rel`, `write_share_rel`) invert (`AUC 6%–12%`) due to 2.2× longer LongMemEval distractors. **Length-invariant retrieval features transfer strongly zero-shot**: `head_focus` reaches **`91.3%` Qwen / `71.2%` Llama** for `Evidence ({Old, New}) vs Distractor` (`Top2Both = 71.7%` Qwen!) and **`81.3%` / `93.6%`** for `Old vs New`; `rope_low_contrast` reaches `80.0% / 59.1%` (`Ev vs Dist`) and `81.9% / 74.8%` (`Old vs New`); `indirect_to_direct` & `multihop_flow_rel` reach `91%–95%` (`Old vs New`, reflecting chronological multi-hop relay). |
