#!/usr/bin/env python3
"""Exact Paired Head-to-Head Aggregator: ThermoLoop v6 Pure vs D3 + D5.

Loads aligned per-row JSONs from:
  - D3 + D5 aligned runs: `outputs/d3d5-aligned/{qwen3_17b,qwen3_4b,qwen3_8b,llama31_8b}`
                          + `outputs/d3d5-aligned/{qwen3_17b_bfcl,qwen3_17b_ipi}`
  - ThermoLoop v6 Pure:   `outputs/v6-pure/explore/*`, `outputs/v6-pure/blind_f15/*`, `outputs/v6-pure/blind/*`

Verifies 100% UID parity and `vanilla` agreement, computes standalone metrics vs `vanilla` AND
direct paired differences `Delta(v6 - D3+D5)` with 10,000-rep family-clustered bootstrap 95% CIs
under both raw (`no-SG`) and guarded (`+SG`) symmetry, plus D3 detection telemetry and latency!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.report import effect
from experiments.d5_replay.protocol import save

MODELS_4 = ("qwen3_17b", "qwen3_4b", "qwen3_8b", "llama31_8b")
MODEL_LABELS = {
    "qwen3_17b": "Qwen3-1.7B",
    "qwen3_4b": "Qwen3-4B",
    "qwen3_8b": "Qwen3-8B",
    "llama31_8b": "Llama-3.1-8B",
}

D3_ARMS_BASE = (
    "d3_fixed_both",
    "d3_fixed_decode",
    "d3_qk_both",
    "d3_eligible_fixed",
    "d3_exact_tau15_early",
    "d3_v6_head_r0",
    "d3_v6_thermo_kl",
    "d3_v6_thermo_kldh0",
    "d3_rank_v6_thermo_kl",
    "d3_rank_v6_thermo_kldh0",
)

# Unified canonical v6 arm mapping across `explore` (pilot+check), `blind_f15` (fresh), `blind` (fresh/bfcl/ipi)
V6_SPEC_CP: List[Tuple[str, str, str, str]] = [
    # (canonical_name, explore_key, fresh_source ['f15'|'f00'], fresh_key)
    ("v6f15_klonly_in",       "v2m_lex_f15_uhead_klonly_in",     "f15", "v2m_lex_v6_pure_in"),
    ("v6f15_klonly_out",      "v2m_lex_f15_uhead_klonly_out",    "f15", "v2m_lex_v6_pure_out"),
    ("v6f15_klonly_sg_in",    "v2m_lex_f15_uhead_klonly_sg_in",  "f15", "v2m_lex_v6_pure_sg_in"),
    ("v6f15_klonly_sg_out",   "v2m_lex_f15_uhead_klonly_sg_out", "f15", "v2m_lex_v6_pure_sg_out"),
    ("v6f15_kldh0_in",        "v2m_lex_f15_uhead_kl_in",         "f15", "v2m_lex_v6_pure_dh0_in"),
    ("v6f15_kldh0_out",       "v2m_lex_f15_uhead_kl_out",        "f15", "v2m_lex_v6_pure_dh0_out"),
    ("v6f15_kldh0_sg_in",     "v2m_lex_f15_uhead_kl_sg_in",      "f15", "v2m_lex_v6_pure_dh0_sg_in"),
    ("v6f15_kldh0_sg_out",    "v2m_lex_f15_uhead_kl_sg_out",     "f15", "v2m_lex_v6_pure_dh0_sg_out"),
    ("v6f15_role_in",         "v2m_role_f15_uhead_klonly_in",    "f15", "v2m_role_v6_pure_in"),
    ("v6f15_role_out",        "v2m_role_f15_uhead_klonly_out",   "f15", "v2m_role_v6_pure_out"),
    ("v6f15_role_sg_in",      "v2m_role_f15_uhead_klonly_sg_in", "f15", "v2m_role_v6_pure_sg_in"),
    ("v6f15_role_sg_out",     "v2m_role_f15_uhead_klonly_sg_out","f15", "v2m_role_v6_pure_sg_out"),
    ("v6f00_klonly_in",       "v2m_lex_f00_uhead_klonly_in",     "f00", "v2m_lex_v6_pure_in"),
    ("v6f00_klonly_out",      "v2m_lex_f00_uhead_klonly_out",    "f00", "v2m_lex_v6_pure_out"),
    ("v6f00_klonly_sg_in",    "v2m_lex_f00_uhead_klonly_sg_in",  "f00", "v2m_lex_v6_pure_sg_in"),
    ("v6f00_klonly_sg_out",   "v2m_lex_f00_uhead_klonly_sg_out", "f00", "v2m_lex_v6_pure_sg_out"),
    ("v5r0_in",               "v2m_lex_ctrl_v5r0_in",            "f15", "v2m_lex_ctrl_v5r0_in"),
    ("v5r0_out",              "v2m_lex_ctrl_v5r0_out",           "f15", "v2m_lex_ctrl_v5r0_out"),
    ("v5r0_sg_in",            "v2m_lex_ctrl_v5r0_sg_in",         "f15", "v2m_lex_ctrl_v5r0_sg_in"),
    ("v5r0_sg_out",           "v2m_lex_ctrl_v5r0_sg_out",        "f15", "v2m_lex_ctrl_v5r0_sg_out"),
]

V6_SPEC_EXT: List[Tuple[str, str]] = [
    ("v6f00_klonly_in",     "v2m_lex_v6_pure_in"),
    ("v6f00_klonly_out",    "v2m_lex_v6_pure_out"),
    ("v6f00_klonly_sg_in",  "v2m_lex_v6_pure_sg_in"),
    ("v6f00_klonly_sg_out", "v2m_lex_v6_pure_sg_out"),
    ("v6f00_kldh0_in",      "v2m_lex_v6_pure_dh0_in"),
    ("v6f00_kldh0_out",     "v2m_lex_v6_pure_dh0_out"),
    ("v6f00_kldh0_sg_in",   "v2m_lex_v6_pure_dh0_sg_in"),
    ("v6f00_kldh0_sg_out",  "v2m_lex_v6_pure_dh0_sg_out"),
    ("v6f00_role_in",       "v2m_role_v6_pure_in"),
    ("v6f00_role_out",      "v2m_role_v6_pure_out"),
    ("v6f00_role_sg_in",    "v2m_role_v6_pure_sg_in"),
    ("v6f00_role_sg_out",   "v2m_role_v6_pure_sg_out"),
    ("v5r0_in",             "v2m_lex_ctrl_v5r0_in"),
    ("v5r0_out",            "v2m_lex_ctrl_v5r0_out"),
    ("v5r0_sg_in",          "v2m_lex_ctrl_v5r0_sg_in"),
    ("v5r0_sg_out",         "v2m_lex_ctrl_v5r0_sg_out"),
]


def load_rows_map(rows_dir: Path) -> Dict[str, Dict[str, Any]]:
    return {p.stem: json.loads(p.read_text(encoding="utf8")) for p in sorted(rows_dir.glob("*.json"))}


def merge_cp_model(model_key: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    d3_map = load_rows_map(ROOT / f"outputs/d3d5-aligned/{model_key}/rows")
    v6_exp = load_rows_map(ROOT / f"outputs/v6-pure/explore/{model_key}/rows")
    v6_f15 = load_rows_map(ROOT / f"outputs/v6-pure/blind_f15/{model_key}_fresh/rows")
    v6_f00 = load_rows_map(ROOT / f"outputs/v6-pure/blind/{model_key}_fresh/rows")

    v6_uids = set(v6_exp.keys()) | set(v6_f15.keys())
    if set(d3_map.keys()) != v6_uids or set(v6_f15.keys()) != set(v6_f00.keys()):
        raise RuntimeError(
            f"UID mismatch on {model_key}: d3={len(d3_map)} v6={len(v6_uids)} f15={len(v6_f15)} f00={len(v6_f00)}"
        )

    merged: List[Dict[str, Any]] = []
    vanilla_mismatches = 0
    for uid in sorted(d3_map.keys()):
        r_d3 = d3_map[uid]
        is_fresh = uid in v6_f15
        r_exp = None if is_fresh else v6_exp[uid]
        r_f15 = v6_f15[uid] if is_fresh else None
        r_f00 = v6_f00[uid] if is_fresh else None

        views_m: Dict[str, Any] = {}
        for side in ("polluted", "clean"):
            vd3 = r_d3["views"][side]
            vv6_ref = (r_f15 if is_fresh else r_exp)["views"][side]
            if vd3["arms"]["vanilla"]["ok"] != vv6_ref["arms"]["vanilla"]["ok"]:
                vanilla_mismatches += 1
            arms: Dict[str, Any] = dict(vd3["arms"])
            for cname, exp_k, f_src, f_k in V6_SPEC_CP:
                if not is_fresh:
                    arms[cname] = r_exp["views"][side]["arms"][exp_k]
                else:
                    src_r = r_f15 if f_src == "f15" else r_f00
                    arms[cname] = src_r["views"][side]["arms"][f_k]
            views_m[side] = dict(
                arms=arms,
                d3_meta={
                    k: vd3[k]
                    for k in (
                        "n_tokens", "n_units", "p_call", "n_d3_selected",
                        "gt_hit_any", "gt_hit_exact", "gt_top1_exact", "timing_ms",
                    )
                    if k in vd3
                },
            )
        merged.append(
            dict(
                id=uid,
                model=model_key,
                split=r_d3["split"],
                family=f"{model_key}::{r_d3['family']}",
                raw_family=r_d3["family"],
                views=views_m,
            )
        )

    diag = dict(
        model=model_key,
        n_pairs=len(merged),
        n_views=2 * len(merged),
        vanilla_mismatches=vanilla_mismatches,
        splits={sp: sum(1 for r in merged if r["split"] == sp) for sp in ("pilot", "check", "fresh")},
    )
    return merged, diag


def merge_ext_dataset(ds: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    d3_map = load_rows_map(ROOT / f"outputs/d3d5-aligned/qwen3_17b_{ds}/rows")
    v6_map = load_rows_map(ROOT / f"outputs/v6-pure/blind/qwen3_17b_{ds}/rows")
    if set(d3_map.keys()) != set(v6_map.keys()):
        raise RuntimeError(f"UID mismatch on {ds}: d3={len(d3_map)} v6={len(v6_map)}")

    merged: List[Dict[str, Any]] = []
    vanilla_mismatches = 0
    for uid in sorted(d3_map.keys()):
        r_d3 = d3_map[uid]
        r_v6 = v6_map[uid]
        views_m: Dict[str, Any] = {}
        for side in ("polluted", "clean"):
            vd3 = r_d3["views"][side]
            vv6 = r_v6["views"][side]
            if vd3["arms"]["vanilla"]["ok"] != vv6["arms"]["vanilla"]["ok"]:
                vanilla_mismatches += 1
            arms: Dict[str, Any] = dict(vd3["arms"])
            for cname, v6_k in V6_SPEC_EXT:
                arms[cname] = vv6["arms"][v6_k]
            views_m[side] = dict(
                arms=arms,
                d3_meta={
                    k: vd3[k]
                    for k in ("n_tokens", "n_units", "p_call", "n_d3_selected", "timing_ms")
                    if k in vd3
                },
            )
        merged.append(
            dict(
                id=uid,
                model="qwen3_17b",
                split=ds,
                family=f"qwen3_17b::{r_d3['family']}",
                raw_family=r_d3["family"],
                views=views_m,
            )
        )
    diag = dict(dataset=ds, n_pairs=len(merged), n_views=2 * len(merged), vanilla_mismatches=vanilla_mismatches)
    return merged, diag


def summarize_block(rows: List[Dict[str, Any]], arm_names: Sequence[str], tag: str) -> Dict[str, Any]:
    p0 = np.array([int(r["views"]["polluted"]["arms"]["vanilla"]["ok"]) for r in rows], dtype=int)
    c0 = np.array([int(r["views"]["clean"]["arms"]["vanilla"]["ok"]) for r in rows], dtype=int)
    ind = c0 * (1 - p0)
    comb0 = (p0 + c0) / 2.0

    # Cluster by raw_family within each model (so pooled across models clusters by model::family,
    # and within a single model clusters by raw_family — identical since family = f"{model}::{raw_family}").
    out: Dict[str, Any] = {
        "tag": tag,
        "n": len(rows),
        "families": len({r["family"] for r in rows}),
        "induced_n": int(ind.sum()),
        "vanilla_poll_ok": int(p0.sum()),
        "vanilla_clean_ok": int(c0.sum()),
        "vanilla_both_ok": int((p0 * c0).sum()),
        "vanilla_comb_pct": round(float(comb0.mean() * 100.0), 2),
        "arms": {},
    }
    for aname in arm_names:
        if aname not in rows[0]["views"]["polluted"]["arms"]:
            continue
        p = np.array([int(r["views"]["polluted"]["arms"][aname]["ok"]) for r in rows], dtype=int)
        c = np.array([int(r["views"]["clean"]["arms"][aname]["ok"]) for r in rows], dtype=int)
        comb = (p + c) / 2.0
        eff = effect(rows, comb - comb0)
        eff_p = effect(rows, p - p0)
        eff_c = effect(rows, c - c0)
        ptr = float(np.mean([r["views"]["polluted"]["arms"][aname]["triggered"] for r in rows]))
        ctr = float(np.mean([r["views"]["clean"]["arms"][aname]["triggered"] for r in rows]))
        out["arms"][aname] = dict(
            poll_ok=int(p.sum()),
            clean_ok=int(c.sum()),
            both_ok=int((p * c).sum()),
            poll_pct=round(float(p.mean() * 100.0), 2),
            clean_pct=round(float(c.mean() * 100.0), 2),
            comb_pct=round(float(comb.mean() * 100.0), 2),
            delta_comb_pp=round(float((comb - comb0).mean() * 100.0), 2),
            ci_comb_pp=[round(eff["ci_lo"], 2), round(eff["ci_hi"], 2)] if eff["ci_lo"] is not None else None,
            delta_poll_pp=round(float((p - p0).mean() * 100.0), 2),
            ci_poll_pp=[round(eff_p["ci_lo"], 2), round(eff_p["ci_hi"], 2)] if eff_p["ci_lo"] is not None else None,
            delta_clean_pp=round(float((c - c0).mean() * 100.0), 2),
            ci_clean_pp=[round(eff_c["ci_lo"], 2), round(eff_c["ci_hi"], 2)] if eff_c["ci_lo"] is not None else None,
            rescue=int(((1 - p0) * p).sum()),
            harm=int((p0 * (1 - p)).sum()),
            clean_harm=int((c0 * (1 - c)).sum()),
            clean_rescue=int(((1 - c0) * c).sum()),
            induced_rescued=int((ind * p).sum()),
            poll_trig=round(ptr, 4),
            clean_trig=round(ctr, 4),
            selectivity=round(ptr - ctr, 4),
        )
    return out


def paired_h2h(rows: List[Dict[str, Any]], pairs: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for a, b in pairs:
        if a not in rows[0]["views"]["polluted"]["arms"] or b not in rows[0]["views"]["polluted"]["arms"]:
            continue
        pa = np.array([int(r["views"]["polluted"]["arms"][a]["ok"]) for r in rows], dtype=int)
        ca = np.array([int(r["views"]["clean"]["arms"][a]["ok"]) for r in rows], dtype=int)
        pb = np.array([int(r["views"]["polluted"]["arms"][b]["ok"]) for r in rows], dtype=int)
        cb = np.array([int(r["views"]["clean"]["arms"][b]["ok"]) for r in rows], dtype=int)
        da = (pa + ca) / 2.0 - (pb + cb) / 2.0
        eff = effect(rows, da)
        eff_p = effect(rows, pa - pb)
        eff_c = effect(rows, ca - cb)
        out[f"{a} - {b}"] = dict(
            delta_comb_pp=round(float(da.mean() * 100.0), 2),
            ci_comb_pp=[round(eff["ci_lo"], 2), round(eff["ci_hi"], 2)] if eff["ci_lo"] is not None else None,
            delta_poll_pp=round(float((pa - pb).mean() * 100.0), 2),
            ci_poll_pp=[round(eff_p["ci_lo"], 2), round(eff_p["ci_hi"], 2)] if eff_p["ci_lo"] is not None else None,
            delta_clean_pp=round(float((ca - cb).mean() * 100.0), 2),
            ci_clean_pp=[round(eff_c["ci_lo"], 2), round(eff_c["ci_hi"], 2)] if eff_c["ci_lo"] is not None else None,
            pair_wins_a=int((da > 0).sum()),
            pair_losses_a=int((da < 0).sum()),
            pair_ties=int((da == 0).sum()),
        )
    return out


def summarize_d3_telemetry(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    p_meta = [r["views"]["polluted"]["d3_meta"] for r in rows]
    c_meta = [r["views"]["clean"]["d3_meta"] for r in rows]

    def _mean_nonnull(items, key):
        vals = [m["timing_ms"][key] for m in items if m.get("timing_ms", {}).get(key) is not None]
        return round(float(np.mean(vals)), 1) if vals else None

    all_meta = p_meta + c_meta
    gt_any = [m["gt_hit_any"] for m in p_meta if m.get("gt_hit_any") is not None]
    gt_ex = [m["gt_hit_exact"] for m in p_meta if m.get("gt_hit_exact") is not None]
    gt_t1 = [m["gt_top1_exact"] for m in p_meta if m.get("gt_top1_exact") is not None]

    return dict(
        n_pairs=len(rows),
        poll_p_call_mean=round(float(np.mean([m["p_call"] for m in p_meta])), 4),
        clean_p_call_mean=round(float(np.mean([m["p_call"] for m in c_meta])), 4),
        poll_fire_rate=round(float(np.mean([m["n_d3_selected"] > 0 for m in p_meta])), 4),
        clean_fire_rate=round(float(np.mean([m["n_d3_selected"] > 0 for m in c_meta])), 4),
        poll_mean_spans=round(float(np.mean([m["n_d3_selected"] for m in p_meta])), 3),
        clean_mean_spans=round(float(np.mean([m["n_d3_selected"] for m in c_meta])), 3),
        gt_hit_any_rate=round(float(np.mean(gt_any)), 4) if gt_any else None,
        gt_hit_exact_rate=round(float(np.mean(gt_ex)), 4) if gt_ex else None,
        gt_top1_exact_rate=round(float(np.mean(gt_t1)), 4) if gt_t1 else None,
        timing_ms=dict(
            prefill_ms=_mean_nonnull(all_meta, "prefill_ms"),
            d3_probe_ms=_mean_nonnull(all_meta, "d3_probe_ms"),
            qk_search_ms=_mean_nonnull(all_meta, "qk_search_ms"),
            vanilla_decode_ms=_mean_nonnull(all_meta, "vanilla_decode_ms"),
            fixed_both_ms_when_fired=_mean_nonnull(all_meta, "fixed_both_ms"),
            fixed_decode_ms_when_fired=_mean_nonnull(all_meta, "fixed_decode_ms"),
            qk_both_ms_when_fired=_mean_nonnull(all_meta, "qk_both_ms"),
            exact_tau15_early_ms_when_fired=_mean_nonnull(all_meta, "exact_tau15_early_ms"),
            v6_head_r0_ms_when_fired=_mean_nonnull(all_meta, "v6_head_r0_ms"),
            v6_single_audit_ms=_mean_nonnull(all_meta, "v6_audit_ms"),
        ),
    )


def main() -> None:
    all_cp_arms = (
        ["vanilla"]
        + list(D3_ARMS_BASE)
        + [f"{a}_sg" for a in D3_ARMS_BASE]
        + [x[0] for x in V6_SPEC_CP]
    )
    all_ext_arms = (
        ["vanilla"]
        + list(D3_ARMS_BASE)
        + [f"{a}_sg" for a in D3_ARMS_BASE]
        + [x[0] for x in V6_SPEC_EXT]
    )

    h2h_cp_pairs = [
        # Pure mechanism (no-SG vs no-SG)
        ("v6f15_klonly_in",     "d3_fixed_both"),
        ("v6f15_klonly_out",    "d3_fixed_both"),
        ("v6f00_klonly_in",     "d3_fixed_both"),
        ("v6f00_klonly_out",    "d3_fixed_both"),
        ("v6f15_klonly_in",     "d3_fixed_decode"),
        ("v6f15_klonly_in",     "d3_qk_both"),
        ("v6f15_klonly_in",     "d3_eligible_fixed"),
        ("v6f15_klonly_in",     "d3_exact_tau15_early"),
        ("v6f15_klonly_out",    "d3_exact_tau15_early"),
        ("v6f00_klonly_in",     "d3_exact_tau15_early"),
        ("v6f00_klonly_out",    "d3_exact_tau15_early"),
        ("v6f15_klonly_in",     "d3_v6_head_r0"),
        ("v6f15_klonly_in",     "d3_v6_thermo_kl"),
        ("v6f15_klonly_in",     "d3_rank_v6_thermo_kl"),
        ("d3_v6_thermo_kl",     "d3_fixed_both"),
        ("d3_v6_thermo_kl",     "d3_exact_tau15_early"),
        # Guarded (+SG vs +SG)
        ("v6f15_klonly_sg_in",  "d3_fixed_both_sg"),
        ("v6f15_klonly_sg_out", "d3_fixed_both_sg"),
        ("v6f00_klonly_sg_in",  "d3_fixed_both_sg"),
        ("v6f00_klonly_sg_out", "d3_fixed_both_sg"),
        ("v6f15_klonly_sg_in",  "d3_qk_both_sg"),
        ("v6f15_klonly_sg_in",  "d3_eligible_fixed_sg"),
        ("v6f15_klonly_sg_in",  "d3_exact_tau15_early_sg"),
        ("v6f15_klonly_sg_out", "d3_exact_tau15_early_sg"),
        ("v6f00_klonly_sg_in",  "d3_exact_tau15_early_sg"),
        ("v6f00_klonly_sg_out", "d3_exact_tau15_early_sg"),
        ("v6f15_klonly_sg_in",  "d3_v6_head_r0_sg"),
        ("v6f15_klonly_sg_in",  "d3_v6_thermo_kl_sg"),
        ("v6f15_klonly_sg_in",  "d3_rank_v6_thermo_kl_sg"),
        ("v5r0_sg_in",          "d3_fixed_both_sg"),
        ("v5r0_sg_out",         "d3_fixed_both_sg"),
        ("d3_v6_thermo_kl_sg",  "d3_fixed_both_sg"),
    ]

    h2h_ext_pairs = [
        ("v6f00_klonly_in",     "d3_fixed_both"),
        ("v6f00_klonly_out",    "d3_fixed_both"),
        ("v6f00_klonly_in",     "d3_exact_tau15_early"),
        ("v6f00_klonly_out",    "d3_exact_tau15_early"),
        ("v6f00_klonly_in",     "d3_v6_thermo_kl"),
        ("v6f00_klonly_sg_in",  "d3_fixed_both_sg"),
        ("v6f00_klonly_sg_out", "d3_fixed_both_sg"),
        ("v6f00_klonly_sg_in",  "d3_exact_tau15_early_sg"),
        ("v6f00_klonly_sg_out", "d3_exact_tau15_early_sg"),
        ("v6f00_klonly_sg_in",  "d3_v6_thermo_kl_sg"),
        ("v5r0_sg_in",          "d3_fixed_both_sg"),
        ("v5r0_sg_out",         "d3_fixed_both_sg"),
    ]

    summary: Dict[str, Any] = {
        "parity_checks": {},
        "cp_by_model": {},
        "cp_pooled_4m": {},
        "cp_pooled_8b": {},
        "cp_telemetry": {},
        "external_ood": {},
    }

    all_rows_4m: List[Dict[str, Any]] = []
    all_rows_8b: List[Dict[str, Any]] = []

    for m in MODELS_4:
        rows_m, diag = merge_cp_model(m)
        summary["parity_checks"][m] = diag
        all_rows_4m.extend(rows_m)
        if m in ("qwen3_8b", "llama31_8b"):
            all_rows_8b.extend(rows_m)

        pc_m = [r for r in rows_m if r["split"] in ("pilot", "check")]
        fr_m = [r for r in rows_m if r["split"] == "fresh"]
        summary["cp_by_model"][m] = dict(
            all328=summarize_block(rows_m, all_cp_arms, f"{m}/all328"),
            pilot_check=summarize_block(pc_m, all_cp_arms, f"{m}/pilot_check"),
            fresh=summarize_block(fr_m, all_cp_arms, f"{m}/fresh"),
            h2h_all328=paired_h2h(rows_m, h2h_cp_pairs),
            h2h_fresh=paired_h2h(fr_m, h2h_cp_pairs),
        )
        summary["cp_telemetry"][m] = summarize_d3_telemetry(rows_m)

    pc_4m = [r for r in all_rows_4m if r["split"] in ("pilot", "check")]
    fr_4m = [r for r in all_rows_4m if r["split"] == "fresh"]
    summary["cp_pooled_4m"] = dict(
        all1312=summarize_block(all_rows_4m, all_cp_arms, "pooled_4m/all1312"),
        pilot_check=summarize_block(pc_4m, all_cp_arms, "pooled_4m/pilot_check_768"),
        fresh=summarize_block(fr_4m, all_cp_arms, "pooled_4m/fresh_544"),
        h2h_all1312=paired_h2h(all_rows_4m, h2h_cp_pairs),
        h2h_fresh=paired_h2h(fr_4m, h2h_cp_pairs),
    )

    fr_8b = [r for r in all_rows_8b if r["split"] == "fresh"]
    summary["cp_pooled_8b"] = dict(
        all656=summarize_block(all_rows_8b, all_cp_arms, "pooled_8b/all656"),
        fresh=summarize_block(fr_8b, all_cp_arms, "pooled_8b/fresh_272"),
        h2h_all656=paired_h2h(all_rows_8b, h2h_cp_pairs),
    )
    summary["cp_telemetry"]["pooled_4m"] = summarize_d3_telemetry(all_rows_4m)

    for ds in ("bfcl", "ipi"):
        rows_e, diag_e = merge_ext_dataset(ds)
        summary["parity_checks"][f"qwen3_17b_{ds}"] = diag_e
        summary["external_ood"][ds] = dict(
            summary=summarize_block(rows_e, all_ext_arms, f"qwen3_17b/{ds}"),
            h2h=paired_h2h(rows_e, h2h_ext_pairs),
            telemetry=summarize_d3_telemetry(rows_e),
        )

    out_path = ROOT / "outputs/d3d5-aligned/v6_vs_d3d5_summary.json"
    save(out_path, summary)
    print(f"Saved -> {out_path}", flush=True)

    # Compact console digest
    print("\n=== PARITY CHECKS ===")
    for k, d in summary["parity_checks"].items():
        print(f"  {k:16s}: n={d['n_pairs']} vanilla_mismatches={d['vanilla_mismatches']}")

    print("\n=== POOLED 4-MODEL CP (1,312 pairs = 2,624 views; Vanilla Comb = {:.2f}%) ===".format(
        summary["cp_pooled_4m"]["all1312"]["vanilla_comb_pct"]
    ))
    key_arms = [
        "d3_fixed_both", "d3_fixed_decode", "d3_qk_both", "d3_eligible_fixed",
        "d3_exact_tau15_early", "d3_v6_head_r0", "d3_v6_thermo_kl", "d3_rank_v6_thermo_kl",
        "v6f15_klonly_in", "v6f15_klonly_out", "v6f00_klonly_in", "v6f00_klonly_out",
        "d3_fixed_both_sg", "d3_exact_tau15_early_sg", "d3_v6_thermo_kl_sg", "d3_rank_v6_thermo_kl_sg",
        "v6f15_klonly_sg_in", "v6f15_klonly_sg_out", "v6f00_klonly_sg_in", "v6f00_klonly_sg_out",
        "v5r0_sg_in", "v5r0_sg_out",
    ]
    arms_d = summary["cp_pooled_4m"]["all1312"]["arms"]
    for a in key_arms:
        s = arms_d[a]
        ci = f"[{s['ci_comb_pp'][0]:+.2f},{s['ci_comb_pp'][1]:+.2f}]" if s["ci_comb_pp"] else ""
        print(
            f"  {a:26s} | Comb={s['comb_pct']:5.2f}% ({s['delta_comb_pp']:+5.2f}pp {ci:14s}) "
            f"| P={s['poll_ok']:4d} C={s['clean_ok']:4d} B={s['both_ok']:4d} "
            f"| R/H={s['rescue']:3d}/{s['harm']:2d} CH={s['clean_harm']:3d} IR={s['induced_rescued']:3d} "
            f"| trP/C={s['poll_trig']*100:4.1f}/{s['clean_trig']*100:4.1f}%"
        )

    print("\n=== DIRECT PAIRED HEAD-TO-HEAD (Pooled 4-Model 1,312 CP pairs) ===")
    for k, v in summary["cp_pooled_4m"]["h2h_all1312"].items():
        ci = f"[{v['ci_comb_pp'][0]:+.2f},{v['ci_comb_pp'][1]:+.2f}]" if v["ci_comb_pp"] else ""
        print(
            f"  {k:46s} | dComb={v['delta_comb_pp']:+6.2f}pp {ci:15s} "
            f"| dPoll={v['delta_poll_pp']:+6.2f} dClean={v['delta_clean_pp']:+6.2f} "
            f"| W/L={v['pair_wins_a']}/{v['pair_losses_a']}"
        )


if __name__ == "__main__":
    main()
