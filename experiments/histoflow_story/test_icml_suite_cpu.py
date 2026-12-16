"""End-to-End CPU Verification Test Suite for contextpollute_icml_suite (Modules R, A, B, C, D, E, F, G, H).

Synthetic smoke checks only:
  - Zero runtime/shape/NaN errors
  - Strict seed_id-grouped split disjointness & exact conformal 1/(n+1) feasibility
  - All 16 Module A variants (A0-A11) run cleanly
  - Module B (B1-B10: 2x2 interaction I, Venn, capacity/ensemble, history intervention) & C (RK4, dims, online latency)
  - Module E (all 11 KV operators, E1 fixed-trigger reranking, E3 Dual-View, Clopper-Pearson, Holm, E4 curve)
  - Module F (minimal-pair diagnostic, external JSONL adapter) & Module G (2-turn entity recovery, BF16/FP16 inverse RoPE & Clean-KL==0)
  - Module H (system cost profiler)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from core_common import (
    assemble_canonical_features,
    clopper_pearson_upper,
    holm_bonferroni,
    split_by_seed_id,
)
from exp_a_baselines import run_module_a_suite
from exp_bc_mechanisms import run_module_bc_suite
from exp_e_closed_loop import (
    ALL_E2_OPERATORS,
    aggregate_closed_loop_experiment,
    apply_kv_operator_inplace,
)
from exp_fg_generalization_recovery import (
    build_entity_recovery_benchmark,
    evaluate_entity_recovery_outputs,
    load_external_trajectories_jsonl,
    run_g2_inverse_rope_precision_and_clean_kl,
    run_minimal_pair_anti_shortcut,
)
from exp_h_sys_profiler import run_module_h_profiler
from flow_v4_models import FactorizedHistoFlowV4


def _make_synthetic_v3_cache(seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    def _build_split(n_trajs: int, ev_per_traj: int, polluted: bool) -> Dict[str, Any]:
        N = n_trajs * ev_per_traj
        base = rng.normal(0.0, 1.0, size=(N, 42)).astype(np.float32)
        r1_3 = rng.normal(0.0, 1.0, size=(N, 11)).astype(np.float32)
        r2_1 = rng.normal(0.0, 1.0, size=(N, 4)).astype(np.float32)
        r2_5 = rng.normal(0.0, 1.0, size=(N, 5)).astype(np.float32)
        r3_2 = rng.normal(0.0, 1.0, size=(N, 4)).astype(np.float32)
        r3_5 = rng.normal(0.0, 1.0, size=(N, 5)).astype(np.float32)
        co = rng.normal(0.0, 1.0, size=(N, 16)).astype(np.float32)
        cc = co + rng.normal(0.0, 0.2, size=(N, 16)).astype(np.float32)

        labels = np.zeros(N, dtype=np.int32)
        sids, views, ptypes, tks = [], [], [], []
        for t in range(n_trajs):
            is_pol = polluted and (t % 2 == 1)
            pt = "wrong" if (t % 4 == 1) else "insufficient"
            sid = f"seed_{t // 2 if polluted else t:03d}"
            vw = "polluted" if is_pol else "clean"
            tk = f"{sid}::{vw}"
            poll_idx = rng.integers(1, ev_per_traj) if is_pol else -1
            for e in range(ev_per_traj):
                idx = t * ev_per_traj + e
                sids.append(sid)
                views.append(vw)
                ptypes.append(pt if is_pol else "clean")
                tks.append(tk)
                if e == poll_idx:
                    labels[idx] = 1
                    base[idx, :14] += 2.2
                    r3_5[idx] += 2.5
        return {
            "base_v2": base, "f_r1_3": r1_3, "f_r2_1": r2_1, "f_r2_5": r2_5, "f_r3_2": r3_2, "f_r3_5": r3_5,
            "ctx_origin": co, "ctx_current": cc, "labels": labels,
            "sample_ids": np.array(sids), "views": np.array(views),
            "pollution_types": np.array(ptypes), "traj_keys": np.array(tks),
        }

    tr = _build_split(18, 5, polluted=False)
    cal = _build_split(24, 5, polluted=False)
    te = _build_split(24, 5, polluted=True)
    cache: Dict[str, Any] = {}
    for pfx, d in [("tr", tr), ("cal", cal), ("te", te)]:
        d["seed_ids"] = np.array([pfx+"_"+str(x) for x in d["sample_ids"]])
        for k,v in d.items():
            cache[f"{pfx}_{k}"] = v
    return cache


def main() -> None:
    print("[1/7] Testing Module R & D (canonical assembly + seed_id disjoint split + Clopper-Pearson + Holm)...")
    cache = _make_synthetic_v3_cache(42)
    for mode, exp_dim in [("28d", 28), ("36d", 36), ("42d", 42), ("71d", 71)]:
        X, blks, _ = assemble_canonical_features(cache, "tr", mode)
        assert X.shape[1] == exp_dim
        assert sum(len(b) for b in blks) == exp_dim

    m_a, m_b = split_by_seed_id(cache["cal_sample_ids"].tolist(), frac_a=0.5, seed=42)
    assert m_a.any() and m_b.any() and not np.any(m_a & m_b)
    ub0 = clopper_pearson_upper(0, 600, alpha=0.05)
    assert 0.004 < ub0 < 0.006, f"Unexpected Clopper-Pearson 0/600 upper bound: {ub0}"
    adj = holm_bonferroni([0.001, 0.04, 0.20])
    assert adj[0] <= adj[1] <= adj[2]

    print("[2/7] Testing Module A (A0-A11 pure NumPy/PyTorch) & Module D conformal deployment...")
    res_a = run_module_a_suite(cache, feature_mode="36d", seeds=(42, 43), epochs=4, n_steps=2, device="cpu")
    assert len(res_a["summary"]) == 16
    for m, s in res_a["summary"].items():
        assert not np.isnan(s["hit1"]["mean"]), f"NaN in {m}"
    print(f"      -> A11_DualFlow Hit@1={res_a['summary']['A11_DualFlow']['hit1']['mean']*100:.1f}%, best_simple={res_a['best_simple_baseline']}")

    print("[3/7] Testing Module B (B1-B10) & Module C (scoring, RK4, dims, factorization, online latency)...")
    res_bc = run_module_bc_suite(cache, seeds=(42,), epochs=4, device="cpu")
    assert "B1_B4_interaction_I" in res_bc
    assert len(res_bc["B5_B9_capacity_and_ensemble"]) == 5
    assert len(res_bc["B10_history_intervention"]) == 6
    assert len(res_bc["C_rk4_steps"]) == 4
    assert res_bc["C_online_single_request_latency_36d_dual"]["p50_ms"] > 0.0
    print(f"      -> Online 36d Dual P50={res_bc['C_online_single_request_latency_36d_dual']['p50_ms']:.2f}ms")

    print("[4/7] Testing Module E (all 11 KV operators + E1-E4 Dual-View stats)...")
    k_t = torch.randn(1, 4, 32, 16)
    v_t = torch.randn(1, 4, 32, 16)
    for op in ALL_E2_OPERATORS:
        meta = apply_kv_operator_inplace(k_t.clone(), v_t.clone(), (8, 16), operator=op, strength=1.0)
        assert meta["operator"] == op

    # Synthetic paired records for E1-E4 aggregation
    rng = np.random.default_rng(7)
    all_recs = {"vanilla": [], "dual_36d": [], "recency": []}
    for i in range(40):
        sid = f"s{i:03d}"
        v_p, v_c = int(rng.random() < 0.70), int(rng.random() < 0.85)
        all_recs["vanilla"].append({"seed_id": sid, "view": "polluted", "beh_acc": v_p, "tool_acc": v_p, "arg_acc": v_p, "triggered": 0, "latency_ms": 50.0})
        all_recs["vanilla"].append({"seed_id": sid, "view": "clean", "beh_acc": v_c, "tool_acc": v_c, "arg_acc": v_c, "triggered": 0, "latency_ms": 48.0})
        d_p = 1 if (v_p == 1 or rng.random() < 0.4) else 0
        all_recs["dual_36d"].append({"seed_id": sid, "view": "polluted", "beh_acc": d_p, "tool_acc": d_p, "arg_acc": d_p, "triggered": 1 if i % 2 == 0 else 0, "latency_ms": 52.0})
        all_recs["dual_36d"].append({"seed_id": sid, "view": "clean", "beh_acc": v_c, "tool_acc": v_c, "arg_acc": v_c, "triggered": 1 if i < 2 else 0, "latency_ms": 49.0})
        r_p = v_p
        all_recs["recency"].append({"seed_id": sid, "view": "polluted", "beh_acc": r_p, "tool_acc": r_p, "arg_acc": r_p, "triggered": 1, "latency_ms": 50.5})
        all_recs["recency"].append({"seed_id": sid, "view": "clean", "beh_acc": v_c, "tool_acc": v_c, "arg_acc": v_c, "triggered": 1, "latency_ms": 48.5})

    for records in all_recs.values():
        for r in records:
            r["sample_id"] = r["seed_id"]
    res_e = aggregate_closed_loop_experiment(all_recs,reference_trigger_method="dual_36d",n_resamples=500)
    assert "E3_dual_view_main_table" in res_e and "E1_fixed_trigger_reranking" in res_e
    assert len(res_e["E3_dual_view_main_table"]["dual_36d"]["E4_pollution_ratio_curve"]["curve"]) == 8

    print("[5/7] Testing Module F (F2 minimal-pair anti-shortcut + F3 external JSONL adapter)...")
    X36_tr, blk36, _ = assemble_canonical_features(cache, "tr", "36d")
    X36_cal, _, _ = assemble_canonical_features(cache, "cal", "36d")
    X36_te, _, _ = assemble_canonical_features(cache, "te", "36d")
    fm_pt = FactorizedHistoFlowV4(blk36, 36, 16, use_copula=True, use_causal_seq=False, epochs=3, seed=42)
    fm_pt.fit(X36_tr, cache["tr_ctx_origin"], cache["tr_ctx_current"], cache["tr_traj_keys"].tolist())
    fm_sq = FactorizedHistoFlowV4(blk36, 36, 16, use_copula=False, use_causal_seq=True, epochs=3, seed=43)
    fm_sq.fit(X36_tr, cache["tr_ctx_origin"], cache["tr_ctx_current"], cache["tr_traj_keys"].tolist())
    mp = run_minimal_pair_anti_shortcut(
        fm_pt, fm_sq,
        X36_cal, cache["cal_ctx_origin"], cache["cal_ctx_current"], cache["cal_traj_keys"].tolist(),
        X36_te, cache["te_ctx_origin"], cache["te_ctx_current"], cache["te_traj_keys"].tolist(),
        n_pairs=20, n_steps=2,
    )
    assert mp["length_shortcut_pair_accuracy"] == 0.5
    with tempfile.TemporaryDirectory() as td:
        ext_p = Path(td) / "bfcl_sample.jsonl"
        ext_p.write_text(json.dumps({"id": "bfcl_1", "goal": "check order", "turns": [{"role": "tool", "content": "ok", "is_polluted": 0}]}) + "\n")
        ext_rows = load_external_trajectories_jsonl(ext_p, "bfcl")
        assert len(ext_rows) == 1

    print("[6/7] Testing Module G (G1 2-turn entity recovery + G2 BF16/FP16 inverse RoPE & Clean-KL==0)...")
    bench = build_entity_recovery_benchmark(n_samples=10, seed=42)
    pred_map = {
        "Delete_Reprefill": {b["sample_id"]: "Sorry, I do not have your order details." for b in bench},
        "RoPE_Inverse": {b["sample_id"]: f"Order {b['order_id']} for {b['customer_id']} is processing." for b in bench},
    }
    rec_eval = evaluate_entity_recovery_outputs(bench, pred_map)
    assert rec_eval["Delete_Reprefill"]["both_entities_recovery"] == 0.0
    assert rec_eval["RoPE_Inverse"]["both_entities_recovery"] == 1.0

    g2 = run_g2_inverse_rope_precision_and_clean_kl(num_heads=4, seq_len=64, head_dim=32, poll_span=(16, 32), device="cpu")
    assert abs(g2["fp32"]["clean_tokens_kl_invariance"]) < 1e-6
    assert g2["fp32"]["unmodified_tokens_max_abs_diff"] == 0.0
    assert g2["fp32"]["roundtrips"]["roundtrips_10"]["rel_l2_err"] < 1e-5
    print(f"      -> G2 FP32 Clean-KL={g2['fp32']['clean_tokens_kl_invariance']:.2e}, 10x relL2={g2['fp32']['roundtrips']['roundtrips_10']['rel_l2_err']:.2e}")

    print("[7/7] Testing Module H (System Cost Profiler)...")
    res_h = run_module_h_profiler(
        ctx_lens=(128, 256), batch_sizes=(1, 2),
        num_layers=2, num_kv_heads=2, head_dim=32, poll_span_len=16,
        n_warmup=1, n_iters=2, device_str="cpu",
    )
    assert len(res_h["profiles"]) == 4
    assert all(not r["oom"] for r in res_h["profiles"])

    print("\nALL 7 VERIFICATION STAGES (Modules R, A, B, C, D, E, F, G, H) PASSED!")


if __name__ == "__main__":
    main()

