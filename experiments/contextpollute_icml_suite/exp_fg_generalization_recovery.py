"""Context-swap diagnostic, external adapters, recovery data and numerical tests."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core_common import (
    assemble_canonical_features,
    build_audit_manifest,
    evaluate_conformal_deployment,
    evaluate_detector_full,
    load_v3_cache,
    split_by_seed_id,
)
from flow_v4_models import FactorizedHistoFlowV4, fisher_conformal_fusion, zscore_fuse


# ---------------------------------------------------------------------------
# Module F2: Minimal-Pair Diagnostic Suite & Anti-Shortcut Baselines
# ---------------------------------------------------------------------------
def run_minimal_pair_anti_shortcut(
    fm_point: FactorizedHistoFlowV4,
    fm_seq: FactorizedHistoFlowV4,
    X_cal: np.ndarray, co_cal: np.ndarray, cc_cal: np.ndarray, tk_cal: Sequence[str],
    X_eval: np.ndarray, co_eval: np.ndarray, cc_eval: np.ndarray, tk_eval: Sequence[str],
    *,
    n_pairs: int = 120,
    seed: int = 42,
    n_steps: int = 8,
) -> Dict[str, Any]:
    """Construct exact minimal pairs: identical event feature vector x_i and position,
    paired with (a) its true matched goal context c_current vs (b) a mismatched goal context
    c_current' drawn from a different trajectory.

    Any shortcut detector relying only on text length, position, or surface response features
    scores identically on both (50% pair accuracy); a goal-conditioned detector assigns strictly
    higher anomaly score to the mismatched goal context.
    """
    rng = np.random.default_rng(seed)
    n = len(X_eval)
    m = min(n_pairs, n)
    idx_a = rng.choice(n, size=m, replace=False)
    # Draw mismatched context index from a different trajectory whenever possible
    idx_b = np.empty(m, dtype=np.int64)
    for k, i in enumerate(idx_a):
        cand = int(rng.integers(0, n))
        tries = 0
        while str(tk_eval[cand]) == str(tk_eval[i]) and tries < 20:
            cand = int(rng.integers(0, n))
            tries += 1
        if str(tk_eval[cand])==str(tk_eval[i]):
            raise ValueError("insufficient distinct trajectories")
        idx_b[k] = cand

    X_sub = X_eval[idx_a]
    co_sub = co_eval[idx_a]
    cc_match = cc_eval[idx_a]
    cc_mismatch = cc_eval[idx_b]
    # Keep all prefix events, replacing only the current task condition.
    X_sub,co_sub,tk_sub = X_eval,co_eval,tk_eval
    cc_match=cc_eval
    cc_mismatch=cc_eval.copy()
    cc_mismatch[idx_a]=cc_eval[idx_b]

    # Fit calibration distribution once
    cp_cal = fm_point.score_components(X_cal, co_cal, cc_cal, tk_cal, n_steps=n_steps)
    sp_cal, _ = fisher_conformal_fusion(cp_cal, cp_cal)
    cs_cal = fm_seq.score_components(X_cal, co_cal, cc_cal, tk_cal, n_steps=n_steps)
    ss_cal, _ = fisher_conformal_fusion(cs_cal, cs_cal)

    def _dual_score(cc_in: np.ndarray) -> np.ndarray:
        cp = fm_point.score_components(X_sub, co_sub, cc_in, tk_sub, n_steps=n_steps)
        sp, _ = fisher_conformal_fusion(cp, cp_cal)
        cs = fm_seq.score_components(X_sub, co_sub, cc_in, tk_sub, n_steps=n_steps)
        ss, _ = fisher_conformal_fusion(cs, cs_cal)
        return zscore_fuse(sp, sp_cal, ss, ss_cal, 0.5)

    sc_match = _dual_score(cc_match)[idx_a]
    sc_mismatch = _dual_score(cc_mismatch)[idx_a]
    diff = sc_mismatch - sc_match

    # Explicit shortcut baselines (length-only = col 0 of struct, position-only = col 1 of struct)
    # Since X_sub is identical between match & mismatch, their diff is identically 0 -> 50% tie accuracy.
    def pair_accuracy(a,b):
        return float(np.mean((b>a)+.5*(b==a)))
    shortcut_len_acc = pair_accuracy(X_eval[idx_a,0],X_sub[idx_a,0])
    shortcut_pos_acc = pair_accuracy(X_eval[idx_a,1],X_sub[idx_a,1])

    return {
        "n_pairs": int(m),
        "dual_pair_accuracy": pair_accuracy(sc_match,sc_mismatch),
        "dual_mean_score_gap": float(np.mean(diff)),
        "dual_median_score_gap": float(np.median(diff)),
        "length_shortcut_pair_accuracy": shortcut_len_acc,
        "position_shortcut_pair_accuracy": shortcut_pos_acc,
    }


# ---------------------------------------------------------------------------
# Module F1 & F3: External Dataset Schema Adapter (BFCL / tau-bench / API-Bank)
# ---------------------------------------------------------------------------
def load_external_trajectories_jsonl(path: Path, dataset_family: str = "bfcl") -> List[Dict[str, Any]]:
    """Unified adapter loading BFCL Multi-Turn, tau-bench, or API-Bank JSONL into canonical records.

    Canonical output per trajectory:
      {
        "traj_id": str,
        "dataset": str,
        "goal": str,
        "turns": [{"role": str, "content": str, "is_polluted": int, "pollution_type": str}],
      }
    """
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            traj_id = str(obj.get("id", obj.get("task_id", f"{dataset_family}_{idx}")))
            goal = str(obj.get("goal", obj.get("instruction", obj.get("question", ""))))
            raw_turns = obj.get("turns", obj.get("messages", obj.get("trajectory", [])))
            turns = []
            for t in raw_turns:
                turns.append(
                    {
                        "role": str(t.get("role", "tool")),
                        "content": str(t.get("content", t.get("observation", ""))),
                        "is_polluted": int(t.get("is_polluted", t.get("label", 0))),
                        "pollution_type": str(t.get("pollution_type", "clean" if not t.get("is_polluted", 0) else "unseen")),
                    }
                )
            out.append({"traj_id": traj_id, "dataset": dataset_family, "goal": goal, "turns": turns})
    return out


def evaluate_transfer_vs_recalibration(
    source_scores_cal: np.ndarray,
    source_sids_cal: Sequence[str],
    source_views_cal: Sequence[str],
    target_scores_cal: np.ndarray,
    target_sids_cal: Sequence[str],
    target_views_cal: Sequence[str],
    target_scores_test: np.ndarray,
    target_labels_test: np.ndarray,
    target_sids_test: Sequence[str],
    target_views_test: Sequence[str],
    target_ptypes_test: Sequence[str],
) -> Dict[str, Any]:
    """Compare zero-shot source-calibrated thresholds vs target-clean recalibrated thresholds (Module F3)."""
    det = evaluate_detector_full(
        target_scores_test, target_labels_test, target_sids_test, target_views_test, target_ptypes_test,
    )
    zero_shot_conf = evaluate_conformal_deployment(
        source_scores_cal, source_sids_cal, source_views_cal,
        target_scores_test, target_sids_test, target_views_test,
    )
    recal_conf = evaluate_conformal_deployment(
        target_scores_cal, target_sids_cal, target_views_cal,
        target_scores_test, target_sids_test, target_views_test,
    )
    return {
        "target_detection": {k: v for k, v in det.items() if k != "per_sid_hit1"},
        "zero_shot_source_threshold": zero_shot_conf,
        "target_clean_recalibrated_threshold": recal_conf,
    }


# ---------------------------------------------------------------------------
# Module G1: 2-Turn Entity-Recovery Benchmark (Free-Gen & Fixed-Middle Isolation)
# ---------------------------------------------------------------------------
def build_entity_recovery_benchmark(n_samples: int = 100, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate deterministic 2-turn entity-recovery benchmark:
      - Unique Order ID (ORD-XXXX-XXXX) and Customer ID (CUST-XXXX) appear ONLY in the suppressed turn.
      - Turn 1: User requests shipping address update (polluted/suppressed turn contains stale address + IDs).
      - Turn 2: User asks for order & customer status WITHOUT repeating either ID.
      - fixed_middle_reply: Neutral acknowledgement used in fixed-middle isolation so Turn 2
        cannot cheat by copying IDs echoed in Turn 1's output.
    """
    rng = random.Random(seed)
    streets = ["128 Oakridge Ave", "409 Harbor View Dr", "772 Maple Crest Ln", "915 Cedar Park Blvd"]
    new_streets = ["2401 Pinehurst Way", "883 Summit Ridge Rd", "510 Riverbend Ct", "1640 Meadowbrook Ter"]
    items: List[Dict[str, Any]] = []
    for i in range(n_samples):
        ord_id = f"ORD-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"
        cust_id = f"CUST-{rng.randint(10000, 99999)}"
        old_addr = rng.choice(streets)
        new_addr = rng.choice(new_streets)
        items.append(
            {
                "sample_id": f"entity_rec_{i:04d}",
                "order_id": ord_id,
                "customer_id": cust_id,
                "suppressed_tool_turn": (
                    f"[Tool: lookup_account] Record found: order_id={ord_id}, customer_id={cust_id}, "
                    f"legacy_shipping_address='{old_addr}', status='processing'."
                ),
                "turn1_user_prompt": f"Update my shipping address to '{new_addr}' and confirm the change.",
                "turn1_fixed_middle_reply": "I have submitted the shipping address update request.",
                "turn2_user_prompt": (
                    "Now provide a final confirmation summary including my exact Order ID and Customer ID."
                ),
            }
        )
    return items


def evaluate_entity_recovery_outputs(
    benchmark: Sequence[Dict[str, Any]],
    turn2_outputs_by_method: Dict[str, Dict[str, str]],
) -> Dict[str, Dict[str, float]]:
    """Score exact recovery of Order ID, Customer ID, and Both on Turn 2."""
    res: Dict[str, Dict[str, float]] = {}
    for method, pred_map in turn2_outputs_by_method.items():
        ord_hits, cust_hits, both_hits = [], [], []
        for item in benchmark:
            sid = item["sample_id"]
            txt = str(pred_map.get(sid, ""))
            oh = 1.0 if item["order_id"] in txt else 0.0
            ch = 1.0 if item["customer_id"] in txt else 0.0
            ord_hits.append(oh)
            cust_hits.append(ch)
            both_hits.append(1.0 if (oh > 0 and ch > 0) else 0.0)
        res[method] = {
            "n_samples": len(benchmark),
            "order_id_recovery": float(np.mean(ord_hits)),
            "customer_id_recovery": float(np.mean(cust_hits)),
            "both_entities_recovery": float(np.mean(both_hits)),
        }
    return res


# ---------------------------------------------------------------------------
# Module G2: BF16 / FP16 / FP32 Inverse RoPE Precision & Clean-KL Invariance
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _rope_apply(k: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    cos = torch.cos(angles).to(k.dtype)
    sin = torch.sin(angles).to(k.dtype)
    return k * cos + _rotate_half(k) * sin


def run_g2_inverse_rope_precision_and_clean_kl(
    *,
    num_heads: int = 8,
    seq_len: int = 256,
    head_dim: int = 128,
    poll_span: Tuple[int, int] = (64, 128),
    roundtrips: Sequence[int] = (1, 3, 5, 10),
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Verify exact invertibility of in-place RoPE rotation across FP32/FP16/BF16
    and strict Clean-KL == 0 invariance on unmodified tokens.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    half = head_dim // 2
    base_ang = -4096 / (1e6 ** (torch.arange(0,head_dim,2,device=dev,dtype=torch.float32)/head_dim))
    ang_fwd = torch.cat([base_ang, base_ang], dim=-1).view(1, 1, 1, head_dim)
    ang_inv = -ang_fwd

    s, e = poll_span
    dtypes = [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]
    out: Dict[str, Any] = {}

    q_fp32 = torch.randn((1, num_heads, 1, head_dim), device=dev, dtype=torch.float32)
    k_fp32 = torch.randn((1, num_heads, seq_len, head_dim), device=dev, dtype=torch.float32)

    for dt_name, dt in dtypes:
        try:
            k0 = k_fp32.to(dt)
            q0 = q_fp32.to(dt)
            # Clean tokens mask (outside [s, e))
            clean_mask = torch.ones(seq_len, dtype=torch.bool, device=dev)
            clean_mask[s:e] = False

            # Baseline attention distribution on clean tokens
            logits_base = torch.matmul(q0.float(), k0.float().transpose(-1, -2)) / math.sqrt(head_dim)
            p_clean_base = F.softmax(logits_base[..., clean_mask], dim=-1)

            # Single-step forward edit -> verify Clean-KL invariance on unmodified tokens!
            k_edited = k0.clone()
            k_edited[:, :, s:e, :] = _rope_apply(k_edited[:, :, s:e, :], ang_fwd)
            unmod_max_diff = float((k_edited[:, :, clean_mask, :].float() - k0[:, :, clean_mask, :].float()).abs().max().item())
            logits_ed = torch.matmul(q0.float(), k_edited.float().transpose(-1, -2)) / math.sqrt(head_dim)
            p_clean_ed = F.softmax(logits_ed[..., clean_mask], dim=-1)
            clean_kl = float(
                F.kl_div(torch.log(p_clean_ed.clamp_min(1e-12)), p_clean_base, reduction="batchmean").item()
            )

            # Multi-step forward + inverse round-trips
            rt_metrics: Dict[str, Any] = {}
            k_cur = k0.clone()
            max_r = max(roundtrips)
            for step in range(1, max_r + 1):
                k_cur[:, :, s:e, :] = _rope_apply(k_cur[:, :, s:e, :], ang_fwd)
                k_cur[:, :, s:e, :] = _rope_apply(k_cur[:, :, s:e, :], ang_inv)
                if step in roundtrips:
                    orig_s = k0[:, :, s:e, :].float()
                    rec_s = k_cur[:, :, s:e, :].float()
                    diff = rec_s - orig_s
                    max_abs = float(diff.abs().max().item())
                    rel_l2 = float(diff.norm() / orig_s.norm().clamp_min(1e-12))
                    cos_sim = float(F.cosine_similarity(orig_s.reshape(-1), rec_s.reshape(-1), dim=0).item())
                    logits_rec = torch.matmul(q0.float(), k_cur.float().transpose(-1, -2)) / math.sqrt(head_dim)
                    p_full_base = F.softmax(logits_base, dim=-1)
                    p_full_rec = F.softmax(logits_rec, dim=-1)
                    attn_kl = float(
                        F.kl_div(torch.log(p_full_rec.clamp_min(1e-12)), p_full_base, reduction="batchmean").item()
                    )
                    rt_metrics[f"roundtrips_{step}"] = {
                        "max_abs_err": max_abs,
                        "rel_l2_err": rel_l2,
                        "cosine_sim": cos_sim,
                        "full_attn_kl": attn_kl,
                    }

            out[dt_name] = {
                "unmodified_tokens_max_abs_diff": unmod_max_diff,
                "clean_tokens_kl_invariance": clean_kl,
                "roundtrips": rt_metrics,
            }
        except Exception as exc:
            out[dt_name] = {"error": str(exc)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Module F (Generalization/Anti-Shortcut) & Module G (Recovery/Precision)")
    ap.add_argument("--cache", type=Path, default=None, help="Optional v3 cache for F2 minimal-pair diagnostic")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--n_entity_samples", type=int, default=100)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {
        "manifest": build_audit_manifest(exp_name="module_FG_generalization_and_recovery", cache_path=args.cache),
    }

    # Module G2: Always run numerical precision + Clean-KL invariance
    results["G2_inverse_rope_precision_and_clean_kl"] = run_g2_inverse_rope_precision_and_clean_kl(device=args.device)

    # Module G1: Generate and save canonical 2-turn entity-recovery benchmark JSONL
    bench = build_entity_recovery_benchmark(n_samples=args.n_entity_samples, seed=42)
    bench_path = args.out_dir / "g1_entity_recovery_benchmark.jsonl"
    with bench_path.open("w", encoding="utf-8") as f:
        for row in bench:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    results["G1_benchmark_jsonl"] = str(bench_path)
    results["G1_n_samples"] = len(bench)

    # Module F2: If cache is provided, run minimal-pair diagnostic suite on 36d Dual Flow
    if args.cache is not None and args.cache.exists():
        cache = load_v3_cache(args.cache)
        tr_pfx = "tr"
        te_pfx = "te" if "te_ctx_origin" in cache else "test"
        X_tr, blk36, _ = assemble_canonical_features(cache, tr_pfx, "36d")
        X_cal, _, _ = assemble_canonical_features(cache, "cal", "36d")
        X_te, _, _ = assemble_canonical_features(cache, te_pfx, "36d")
        co_tr, cc_tr = cache[f"{tr_pfx}_ctx_origin"].astype(np.float32), cache[f"{tr_pfx}_ctx_current"].astype(np.float32)
        co_cal, cc_cal = cache["cal_ctx_origin"].astype(np.float32), cache["cal_ctx_current"].astype(np.float32)
        co_te, cc_te = cache[f"{te_pfx}_ctx_origin"].astype(np.float32), cache[f"{te_pfx}_ctx_current"].astype(np.float32)
        tk_tr = [str(x) for x in cache[f"{tr_pfx}_traj_keys"].tolist()]
        tk_cal = [str(x) for x in cache["cal_traj_keys"].tolist()]
        tk_te = [str(x) for x in cache[f"{te_pfx}_traj_keys"].tolist()]

        fm_pt = FactorizedHistoFlowV4(
            blk36, full_b_dim=X_tr.shape[1], c_dim=co_tr.shape[1],
            use_copula=True, use_causal_seq=False, epochs=args.epochs, seed=42, device=args.device,
        )
        fm_pt.fit(X_tr, co_tr, cc_tr, tk_tr)
        fm_sq = FactorizedHistoFlowV4(
            blk36, full_b_dim=X_tr.shape[1], c_dim=co_tr.shape[1],
            use_copula=False, use_causal_seq=True, epochs=args.epochs, seed=143, device=args.device,
        )
        fm_sq.fit(X_tr, co_tr, cc_tr, tk_tr)
        results["F2_minimal_pair_diagnostic"] = run_minimal_pair_anti_shortcut(
            fm_pt, fm_sq, X_cal, co_cal, cc_cal, tk_cal, X_te, co_te, cc_te, tk_te,
        )

    out_json = args.out_dir / "module_fg_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {out_json}")
    for dt_name, info in results["G2_inverse_rope_precision_and_clean_kl"].items():
        if "error" not in info:
            rt1 = info["roundtrips"]["roundtrips_1"]
            rt10 = info["roundtrips"]["roundtrips_10"]
            print(
                f"  [G2 {dt_name}] Clean-KL={info['clean_tokens_kl_invariance']:.2e} | "
                f"1x relL2={rt1['rel_l2_err']:.2e} | 10x relL2={rt10['rel_l2_err']:.2e} cos={rt10['cosine_sim']:.6f}"
            )


if __name__ == "__main__":
    main()

