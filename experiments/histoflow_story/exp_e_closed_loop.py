"""KV operators and paired offline statistics. Use run_rollouts.py for generation."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from core_common import (
    build_audit_manifest,
    clopper_pearson_upper,
    compute_e4_pollution_ratio_curve,
    extract_seed_id,
    holm_bonferroni,
    paired_bootstrap_ci,
)


ALL_E2_OPERATORS = (
    "vanilla",
    "delete_reprefill",
    "hard_mask",
    "soft_logit_bias",
    "key_scaling",
    "value_scaling",
    "random_rotation",
    "orig_d5",
    "nyquist",
    "adaptive",
    "nyq_adapt",
)


# ---------------------------------------------------------------------------
# KV-Cache Intervention Operators (All 11 E2 Operators)
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_kv_operator_inplace(
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
    span: Tuple[int, int],
    *,
    operator: str,
    strength: float = 1.0,
    inv_freq: Optional[torch.Tensor] = None,
    layer_idx: int = 0,
    num_layers: int = 32,
    head_weights: Optional[torch.Tensor] = None,
    seed: int = 42,
    query_pos: Optional[int] = None,
    start_layer_frac: float = 0.15,
) -> Dict[str, Any]:
    """Apply one of the 11 E2 operators to a KV layer slice [B, H, S, D] on token range [s, e).

    Returns metadata including any additive attention logit bias (for hard_mask / soft_logit_bias)
    and whether the operator is analytically reversible.
    """
    s, e = span
    meta: Dict[str, Any] = {"operator": operator, "reversible": False, "attn_bias_val": 0.0}
    if operator == "vanilla" or e <= s:
        meta["reversible"] = True
        return meta

    k_slice = k_tensor[:, :, s:e, :]
    v_slice = v_tensor[:, :, s:e, :]
    H, D = k_slice.shape[1], k_slice.shape[3]
    half = D // 2

    if operator == "hard_mask":
        meta["attn_bias_val"] = -1e4
        meta["reversible"] = True
        return meta

    if operator == "soft_logit_bias":
        meta["attn_bias_val"] = -4.0 * float(strength)
        meta["reversible"] = True
        return meta

    if operator == "key_scaling":
        alpha = max(0.05, 1.0 - 0.85 * float(strength))
        k_slice.mul_(alpha)
        meta["scale"] = alpha
        meta["reversible"] = True
        return meta

    if operator == "value_scaling":
        alpha = max(0.05, 1.0 - 0.85 * float(strength))
        v_slice.mul_(alpha)
        meta["scale"] = alpha
        meta["reversible"] = True
        return meta

    if operator == "random_rotation":
        gen = torch.Generator(device=k_slice.device)
        gen.manual_seed(seed + 131 * layer_idx)
        q_mat, _ = torch.linalg.qr(torch.randn((D, D), generator=gen, device=k_slice.device, dtype=torch.float32))
        q_mat = q_mat.to(k_slice.dtype)
        k_tensor[:, :, s:e, :] = torch.matmul(k_slice, q_mat)
        meta["reversible"] = True
        return meta

    if operator in ("orig_d5", "nyquist", "adaptive", "nyq_adapt"):
        # Phase-angle RoPE rotation in-place on K
        if layer_idx < int(num_layers*start_layer_frac):
            meta.update(reversible=True,skipped=True)
            return meta
        if inv_freq is None:
            inv_freq = 1.0/(1000000.0**(torch.arange(0,D,2,device=k_slice.device,dtype=torch.float32)/D))
        inv_f = inv_freq.to(device=k_slice.device,dtype=torch.float32)
        pos = k_tensor.size(2) if query_pos is None else query_pos
        distance = max(4096,min(16384,2*pos)) if operator in ("adaptive","nyq_adapt") else 4096
        delta = -float(distance)*float(strength)
        weight = torch.ones_like(inv_f)
        if operator in ("nyquist","nyq_adapt"):
            wl = 2*math.pi/inv_f.clamp(min=1e-12)
            weight = torch.sigmoid(3.0*(torch.log(wl)-math.log(2*max(256.,abs(delta)))))
        angles = delta*weight*inv_f
        meta["delta"] = delta
        ang_full = torch.cat([angles,angles]).view(1,1,1,D)

        if head_weights is not None:
            hw = head_weights.to(device=k_slice.device, dtype=torch.float32).view(1, H, 1, 1)
            ang_full = ang_full * hw

        v = k_slice.float()
        k_slice.copy_((v*ang_full.cos()+_rotate_half(v)*ang_full.sin()).to(k_slice.dtype))
        meta["reversible"] = True
        meta["applied_angles_shape"] = list(ang_full.shape)
        return meta

    if operator == "delete_reprefill":
        # Irreversible token deletion (handled at prompt/KV rebuild level on full model)
        meta["reversible"] = False
        return meta

    raise ValueError(f"Unknown E2 operator: {operator}")


# ---------------------------------------------------------------------------
# Module E3 & E4 Statistical Aggregator (Exact ICML Reporting Contract)
# ---------------------------------------------------------------------------
def compute_e3_dual_view_metrics(
    records: Sequence[Dict[str, Any]],
    vanilla_records: Sequence[Dict[str, Any]],
    *,
    n_resamples: int = 10000,
) -> Dict[str, Any]:
    """Compute full E3 paired Dual-View table + E4 pollution-ratio curve.

    Each record contains:
      {
        "sample_id": str, "seed_id": str,
        "view": "polluted" | "clean",
        "beh_acc": 0 | 1,
        "tool_acc": 0 | 1,
        "arg_acc": 0 | 1,
        "triggered": 0 | 1,
        "latency_ms": float,
      }
    """
    def index(rows,view):
        out={}
        for r in rows:
            if r["view"] not in ("clean","polluted"):
                raise ValueError("invalid view")
            if r["view"] != view: continue
            sid=str(r["sample_id"])
            if sid in out: raise ValueError("duplicate sample/view: "+sid)
            out[sid]=r
        return out
    m_pol,m_cln,v_pol,v_cln = [index(src,v) for src in (records,vanilla_records) for v in ("polluted","clean")]
    if not m_pol or not m_pol.keys()==m_cln.keys()==v_pol.keys()==v_cln.keys():
        raise ValueError("incomplete method/vanilla or view pairing")
    common=sorted(m_pol)
    groups=[]
    for s in common:
        ids={extract_seed_id(m[s]["seed_id"]) for m in (m_pol,m_cln,v_pol,v_cln)}
        if len(ids)!=1: raise ValueError("seed mismatch "+s)
        groups.append(ids.pop())

    pol_m = [int(m_pol[s]["beh_acc"]) for s in common]
    pol_v = [int(v_pol[s]["beh_acc"]) for s in common]
    cln_m = [int(m_cln[s]["beh_acc"]) for s in common]
    cln_v = [int(v_cln[s]["beh_acc"]) for s in common]

    # Wins / Losses on Polluted & Clean
    pol_wins = sum(1 for a, b in zip(pol_m, pol_v) if a == 1 and b == 0)
    pol_losses = sum(1 for a, b in zip(pol_m, pol_v) if a == 0 and b == 1)
    cln_wins = sum(1 for a, b in zip(cln_m, cln_v) if a == 1 and b == 0)
    cln_harm = sum(1 for a, b in zip(cln_m, cln_v) if a == 0 and b == 1)

    # Trigger rates & Conditional Degradation Rate P(harm | triggered on clean)
    pol_trig = [int(m_pol[s]["triggered"]) for s in common]
    cln_trig = [int(m_cln[s]["triggered"]) for s in common]
    n_cln_trig = sum(cln_trig)
    cond_harm = sum(
        1 for s in common if int(m_cln[s]["triggered"]) == 1 and int(m_cln[s]["beh_acc"]) == 0 and int(v_cln[s]["beh_acc"]) == 1
    )
    cond_deg_rate = float(cond_harm / n_cln_trig) if n_cln_trig > 0 else 0.0

    # ToolAcc & Arg|Tool
    pol_tool = [int(m_pol[s].get("tool_acc", m_pol[s]["beh_acc"])) for s in common]
    pol_arg_given_t = [
        int(m_pol[s].get("arg_acc", m_pol[s]["beh_acc"]))
        for s in common if int(m_pol[s].get("tool_acc", m_pol[s]["beh_acc"])) == 1
    ]
    lats = [float(m_pol[s].get("latency_ms", 0.0)) for s in common] + [float(m_cln[s].get("latency_ms", 0.0)) for s in common]

    boot_pol = paired_bootstrap_ci(pol_m,pol_v,groups,n_resamples=n_resamples)
    boot_cln = paired_bootstrap_ci(cln_m,cln_v,groups,n_resamples=n_resamples)
    e4 = compute_e4_pollution_ratio_curve(pol_m,pol_v,cln_m,cln_v,groups,n_resamples=n_resamples)
    harmed={g for g,m,v in zip(groups,cln_m,cln_v) if v and not m}

    return {
        "n_paired_seeds": len(set(groups)), "n_paired_samples":len(common),
        "polluted_beh_acc": float(np.mean(pol_m)),
        "polluted_delta": float(np.mean(pol_m) - np.mean(pol_v)),
        "polluted_W_L": f"{pol_wins}/{pol_losses}",
        "polluted_bootstrap": boot_pol,
        "clean_beh_acc": float(np.mean(cln_m)),
        "clean_delta": float(np.mean(cln_m) - np.mean(cln_v)),
        "clean_W_L": f"{cln_wins}/{cln_harm}",
        "clean_harm_rate": float(cln_harm / len(common)),
        "seed_any_harm_95_upper": clopper_pearson_upper(len(harmed),len(set(groups)),alpha=.05),
        "harm_given_originally_correct": cln_harm/sum(cln_v) if sum(cln_v) else None,
        "clean_trigger_rate": float(np.mean(cln_trig)),
        "polluted_trigger_rate": float(np.mean(pol_trig)),
        "harm_given_triggered": cond_deg_rate if n_cln_trig else None,
        "polluted_tool_acc": float(np.mean(pol_tool)),
        "polluted_arg_given_tool": float(np.mean(pol_arg_given_t)) if pol_arg_given_t else 0.0,
        "latency_p50_ms": float(np.percentile(lats, 50)) if lats else 0.0,
        "latency_p95_ms": float(np.percentile(lats, 95)) if lats else 0.0,
        "E4_pollution_ratio_curve": e4,
    }


def evaluate_e1_fixed_trigger_reranking(
    method_records_map: Dict[str, List[Dict[str, Any]]],
    vanilla_records: List[Dict[str, Any]],
    *,
    reference_trigger_method: str = "dual_36d",
    n_resamples: int = 10000,
) -> Dict[str, Any]:
    """Only compare rollouts actually generated with the same trigger mask."""
    def mask(rows):
        return {(r["sample_id"],r["view"]):bool(r["triggered"]) for r in rows}
    ref=mask(method_records_map[reference_trigger_method])
    return {name:compute_e3_dual_view_metrics(rows, vanilla_records,n_resamples=n_resamples)
            for name,rows in method_records_map.items() if mask(rows)==ref}


def aggregate_closed_loop_experiment(
    all_method_records: Dict[str, List[Dict[str, Any]]],
    *,
    vanilla_key: str = "vanilla",
    reference_trigger_method: Optional[str] = None,
    n_resamples: int = 10000,
) -> Dict[str, Any]:
    vanilla_recs = all_method_records[vanilla_key]
    e3_table: Dict[str, Any] = {}
    p_vals, keys = [], []
    for name, recs in all_method_records.items():
        if name == vanilla_key:
            continue
        res = compute_e3_dual_view_metrics(recs, vanilla_recs, n_resamples=n_resamples)
        e3_table[name] = res
        keys.append(name)
        p_vals.append(res["polluted_bootstrap"]["p_two_sided"])

    adj = holm_bonferroni(p_vals)
    for k, ap in zip(keys, adj):
        e3_table[k]["holm_adjusted_p_polluted"] = float(ap)

    out: Dict[str, Any] = {
        "manifest": build_audit_manifest(exp_name="module_E_closed_loop_E1_E4"),
        "E3_dual_view_main_table": e3_table,
    }
    if reference_trigger_method and reference_trigger_method in all_method_records:
        out["E1_fixed_trigger_reranking"] = evaluate_e1_fixed_trigger_reranking(
            {k: v for k, v in all_method_records.items() if k != vanilla_key},
            vanilla_recs,
            reference_trigger_method=reference_trigger_method,
            n_resamples=n_resamples,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Module E (E1-E4) Closed-Loop Intervention & Dual-View Evaluator")
    ap.add_argument("--records_json", type=Path, help="Pre-recorded per-trajectory Dual-View records JSON for E1-E4 aggregation")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--reference_trigger_method", type=str, default=None)
    ap.add_argument("--n_resamples", type=int, default=10000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.records_json is None:
        raise SystemExit(
            "Provide --records_json for E1-E4 statistical aggregation, or import apply_kv_operator_inplace "
            "inside your live GPU rollout runner."
        )

    all_recs = json.loads(args.records_json.read_text(encoding="utf-8"))
    res = aggregate_closed_loop_experiment(
        all_recs,
        reference_trigger_method=args.reference_trigger_method,
        n_resamples=args.n_resamples,
    )
    out_json = args.out_dir / "module_e_summary.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_json}")
    for name, row in res["E3_dual_view_main_table"].items():
        print(
            f"  {name:<22} Pol={row['polluted_beh_acc']*100:5.2f}% ({row['polluted_delta']*100:+5.2f}, W/L={row['polluted_W_L']}) | "
            f"Cln={row['clean_beh_acc']*100:5.2f}% ({row['clean_delta']*100:+5.2f}, SeedHarm95UB={row['seed_any_harm_95_upper']*100:4.2f}%) | "
            f"Holm-p={row['holm_adjusted_p_polluted']:.4f}"
        )


if __name__ == "__main__":
    main()

