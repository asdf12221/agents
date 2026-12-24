"""Aggregation, paired contrasts, and compact JSON/Markdown report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .trajectory import fit_layer_feedback_gains


def summarize_study1_trajectory(records: Sequence[dict]) -> dict:
    """Summarize Study 1 across layouts and outcome regimes (both_correct vs both_late vs both_early)."""
    eligible_recs = [r for r in records if r.get("eligible") and "traces" in r]
    if not eligible_recs:
        return {"n_eligible_pairs": 0}

    far_layers = eligible_recs[0]["far_layers"]
    n_layers = len(eligible_recs[0]["traces"][0]["D_pre"])
    all_layers = list(range(n_layers))

    by_layout = {}
    for layout in ("wide", "back"):
        sub = [r for r in eligible_recs if r["layout"] == layout]
        if not sub:
            continue
        outcomes: Dict[str, int] = {}
        for r in sub:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1

        regimes = {}
        for regime in ("both_correct", "both_late", "both_early"):
            rsub = [r for r in sub if r["outcome"] == regime]
            if len(rsub) >= 2:
                regimes[regime] = fit_layer_feedback_gains(rsub, far_layers)

        by_layout[layout] = {
            "n_pairs": len(sub),
            "outcome_counts": outcomes,
            "far_band_all": fit_layer_feedback_gains(sub, far_layers),
            "full_depth_all": fit_layer_feedback_gains(sub, all_layers),
            "by_regime": regimes,
        }

    max_acc_err = max(
        tr["accounting_error"]
        for r in eligible_recs
        for tr in r["traces"]
    )
    return {
        "n_eligible_pairs": len(eligible_recs),
        "far_layers": far_layers,
        "max_residual_accounting_error": float(max_acc_err),
        "by_layout": by_layout,
    }


def summarize_study2_hypotheses(records: Sequence[dict], head_ranking: dict, head_ablation: dict) -> dict:
    """Aggregate H1/H2/H3/H4 causal diagnostics with task-level intervals."""
    diags = []
    for r in records:
        if not r.get("eligible") or "hypotheses" not in r:
            continue
        for side_rec in r["hypotheses"]:
            diags.append(side_rec["diagnostics"])

    if not diags:
        return {"n_requests": 0}

    def _mean(key: str) -> float:
        vals = [float(d[key]) for d in diags if d[key] is not None and np.isfinite(d[key])]
        return float(np.mean(vals)) if vals else float("nan")

    base_opp_rate = float(np.mean([d["base_attn_opposes_orig"] for d in diags]))
    cross_flip_rate = float(np.mean([d["cross_attn_flips_sign"] for d in diags]))
    zero_D_pull = _mean("zero_D_pull_toward_orig")
    base_damp = _mean("base_anti_leader_damp")
    kv_nonleader_damp = _mean("kv_suppress_nonleader_damp")
    kv_leader_damp = _mean("kv_suppress_leader_damp")
    damp_axis = _mean("damp_frac_axis")
    damp_orth = _mean("damp_frac_orth")
    axis_to_orth = damp_axis / max(abs(damp_orth), 1e-4)
    mlp_comp = _mean("mlp_comp_ratio_on_zeroA")

    # No automatic verdicts. The hypotheses are not mutually exclusive.
    strata = {}
    for layout in ("wide", "back"):
        rows = [r for r in records if r.get("layout")==layout and r.get("hypotheses")]
        if rows:
            strata[layout] = paired_diagnostics(rows)
    return {
        "n_requests": len(diags),
        "n_compensation_ratio": sum(d["mlp_comp_ratio_on_zeroA"] is not None for d in diags),
        "metrics": {
            "base_attn_opposes_orig_rate": base_opp_rate,
            "cross_boundary_attn_flip_rate": cross_flip_rate,
            "base_anti_leader_damp_mean": base_damp,
            "zero_D_pull_toward_orig_mean": zero_D_pull,
            "kv_suppress_nonleader_damp_mean": kv_nonleader_damp,
            "kv_suppress_leader_damp_mean": kv_leader_damp,
            "damp_frac_axis_mean": damp_axis,
            "damp_frac_orth_mean": damp_orth,
            "axis_to_orth_damp_ratio": axis_to_orth,
            "mlp_comp_ratio_on_zeroA_mean": mlp_comp,
        },
        "by_layout": strata,
        "head_ranking": head_ranking,
        "head_ablation": head_ablation,
    }


def write_markdown_report(summary: dict, out_path: Path) -> None:
    """Write a concise, publication-style Markdown summary of all 3 studies."""
    lines = [
        f"# Feedback Dynamics & Flow Matching Transfer Report — {summary.get('model_name', 'unknown')}",
        "",
        f"- Stage: `{summary.get('stage')}` | Layers: `{summary.get('layers')}` | Pivot: `{summary.get('pivot')}` | Far band: `{summary.get('far_layers')}`",
        "",
    ]

    lines.append(f"Coverage (pairs) {summary.get('coverage',{})}")
    if summary.get("audit"):
        lines.append("Data construction only. No weights loaded.")
    s1 = summary.get("study1_trajectory")
    if s1 and s1.get("n_eligible_pairs", 0) > 0:
        lines.append("## Study 1: Sub-Layer Sawtooth Dynamics & Loop Gain")
        lines.append(f"- Eligible pairs: `{s1['n_eligible_pairs']}` | Max residual accounting error: `{s1['max_residual_accounting_error']:.2e}`")
        for layout, info in s1.get("by_layout", {}).items():
            fb = info["far_band_all"]
            bs = fb["band_stats"]
            opp_pct = 100.0 * bs["mlp_exceeds_attn"] / max(bs["attn_opposes_D"], 1)
            lines.append(
                f"- **{layout}** (`n={info['n_pairs']}`, outcomes={info['outcome_counts']}): "
                f"cum `G_D={fb['cum_G_D']:.3f}`, `G_B={fb['cum_G_B']:.3f}`, `G_S={fb['cum_G_S']:.3f}` | "
                f"MLP overwhelms Attn: `{bs['mlp_exceeds_attn']}/{bs['attn_opposes_D']} ({opp_pct:.1f}%)`"
            )
        lines.append("")

    s2 = summary.get("study2_hypotheses")
    if s2 and s2.get("n_requests", 0) > 0:
        m = s2["metrics"]
        lines.append("## Study 2: Causal Discrimination of Hypotheses H1–H4")
        lines.append(f"- Requests evaluated: `{s2['n_requests']}`")
        lines.append(f"- Base Attn opposes `D_orig`: `{100.0 * m['base_attn_opposes_orig_rate']:.1f}%` | Joint base opposition and verified cross flip: `{100.0 * m['cross_boundary_attn_flip_rate']:.1f}%`")
        lines.append(f"- `zero_D` pull toward `D_orig`: `{m['zero_D_pull_toward_orig_mean']:.3f}` (vs base damp `{m['base_anti_leader_damp_mean']:.3f}`)")
        lines.append(f"- H2 KV check: base damp `{m['base_anti_leader_damp_mean']:.3f}`, suppress non-leader `{m['kv_suppress_nonleader_damp_mean']:.3f}`, suppress leader `{m['kv_suppress_leader_damp_mean']:.3f}`")
        lines.append(f"- H3 Isotropy check: axis damp `{m['damp_frac_axis_mean']:.3f}` vs orth damp `{m['damp_frac_orth_mean']:.3f}` (ratio `{m['axis_to_orth_damp_ratio']:.2f}x`)")
        lines.append(f"- Far-band Attn->MLP compensation ratio on `zeroA`: `{m['mlp_comp_ratio_on_zeroA_mean']:.3f}`")
        for layout, info in s2["by_layout"].items():
            lines.append(f"### {layout} (family-clustered descriptive intervals)")
            lines.append(f"Families {info['families']}, pairs {info['pairs']}")
            for key, v in info["contrasts"].items():
                lines.append(f"- {key} = {v['mean']:.3f}, 95% CI {v['ci95']}, n={v['n']} observations across {v['families']} families")
        lines.append("")

    s3 = summary.get("study3_flow_transfer")
    if s3:
        lines.append("## Study 3: Flow Matching Method Transfer Validation")
        ta = s3.get("transfer_a_cross_layout", {})
        if ta.get("status") == "ok":
            pm = ta["pair_hijack_metrics"]
            lines.append(f"- **Transfer A (Wide healthy -> Back hijack)** (`n_train={ta['n_train_req']}`, `n_test={ta['n_test_req']}`, `hijack={ta['n_test_hijack']}`):")
            for k, v in pm.items():
                lines.append(f"  - `{k}`: AUROC `{v['auroc']:.3f}`, AUPRC `{v['auprc']:.3f}`, TPR@10%FPR `{v['tpr_at_10fpr']:.3f}`")
        lines.append(f"- Transfer A status = {ta.get('status')}, valid test pairs = {ta.get('n_test_pairs_scored')}")
        for name, stats in s3.get("transfer_b_causal_sensitivity",{}).get("arms",{}).items():
            lines.append(f"- Transfer B {name}, mean paired Flow change = {stats['paired_flow_delta']}")
        tc = s3.get("transfer_c_flow_gated_steering", {})
        if tc.get("status") == "ok":
            lines.append(f"- **Transfer C (Two-pass Flow-Gated MLP Damping, tau={tc['tau']:.3f})**:")
            for lay, linfo in tc.get("layouts", {}).items():
                lines.append(f"  - `{lay}` (`n={linfo['n_pairs']}`, trig=`{100.0*linfo['trigger_rate']:.1f}%`): both_correct={linfo['both_correct']}, rescue={linfo['rescue']}, harm={linfo['harm']}")
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf8")

def paired_diagnostics(rows):
    """Contrasts use the same prompt, dose and endpoint on both arms."""
    from collections import defaultdict
    buckets = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    gains = defaultdict(list)
    families = set()
    for idx, r in enumerate(rows):
        family = r.get("meta", {}).get("family", idx)
        families.add(family)
        pair = r["hypotheses"]
        for sr in pair:
            arms = sr["arms"]
            d = sr["D_orig"]
            base = arms["base"]
            sign = sr["sign_orig"]

            def add(key, value):
                buckets[key][family].append(float(value))

            add("axis_minus_orth_damping", sr["diagnostics"]["damp_frac_axis"]-sr["diagnostics"]["damp_frac_orth"])
            add("kv_nonleader_minus_leader_damping", sr["diagnostics"]["kv_suppress_nonleader_damp"]-sr["diagnostics"]["kv_suppress_leader_damp"])
            # Half-push is discriminating. After crossing, both hypotheses
            # predict the same absolute direction.
            if abs(d) > .5:
                for name in ("base","push_half","zero_D","push_cross","push_same"):
                    a = arms[name]
                    mid = a["D_mid"]*sign
                    ok = {"push_half": 0 < mid < abs(d), "zero_D": abs(mid) <= .1,
                          "push_cross": mid < 0, "push_same": mid > abs(d), "base": True}
                    if not ok[name]:
                        counts[name+"_missed_target"] += 1
                        continue
                    counts[name+"_achieved"] += 1
                    add(name+"_first_A_along_original", sign*a["first_attn"])
                    add(name+"_total_A_along_original", sign*a["dD_far_a"])
                    add(name+"_change_A_along_original", sign*(a["dD_far_a"]-base["dD_far_a"]))
                    if name == "push_cross" and sign*base["dD_far_a"] < 0:
                        add("cross_flip_given_base_opposition", sign*a["dD_far_a"] > 0)
                    if a["event_mass_and_write"]:
                        leader = int(d > 0)
                        ev = next(iter(a["event_mass_and_write"].values()))
                        for label, i in (("leader",leader), ("other",1-leader)):
                            add(name+"_first_"+label+"_mass", ev[i][0])
                            add(name+"_first_"+label+"_signed_write", sign*ev[i][1])
            for name in ("toward_gold","toward_foil"):
                push = arms[name]
                truth = 2*sr["side"]-1
                add(name+"_first_token_correct", push["choice"]=="correct")
                add(name+"_achieved_dose", abs(push["D_mid"]-base["D_mid"]))
                if "full_choice" not in push:
                    continue
                before = r["base"][sr["side"]]["choice"]
                counts["baseline_"+before] += int(name=="toward_gold")
                for lock in ("","A","M"):
                    arm = arms[name+lock]
                    choice = arm["full_choice"]
                    add(name+lock+"_full_correct",choice=="correct")
                    add(name+lock+"_invalid_or_other",choice not in ("correct","foil"))
                    counts[name+lock+"_rescued"] += int(before!="correct" and choice=="correct")
                    counts[name+lock+"_harmed"] += int(before=="correct" and choice!="correct")
                    if lock:
                        add(name+"_responsive_"+lock+"_full_effect",
                            int(push["full_choice"]=="correct")-int(choice=="correct"))
                        add(name+"_responsive_"+lock+"_margin_effect",push["margin"]-arm["margin"])
                        add(name+"_responsive_"+lock+"_given_"+before,
                            int(push["full_choice"]=="correct")-int(choice=="correct"))
                add(name+"_attention_change_gold", truth*(push["dD_far_a"]-base["dD_far_a"]))
        for tag in ("base","fixed_early","fixed_late"):
            for field in ("dD_far_a","dD_far_m","D_final"):
                x,y = [sr["arms"][tag][field] for sr in pair]
                # These are paired measurements, one value per family variant.
                add(tag+"_shared_"+field,(x+y)/2)
                add(tag+"_request_"+field,(y-x)/2)
        for field in ("D_mid","dD_far_a","dD_far_m","D_final"):
            # Compare +/-2 on each side, composing the two paired interventions.
            def diff(side):
                a = pair[side]["arms"]
                return (a["fixed_late"][field]-a["fixed_early"][field])/4
            gains[field].append((diff(0)+diff(1))/2)
    rng = np.random.default_rng(2051120)
    contrasts = {}
    for key, groups in buckets.items():
        vals = np.array([np.mean(x) for x in groups.values()])
        ci = None
        if len(vals) >= 2:
            samples = rng.choice(vals, size=(2000,len(vals))).mean(1)
            ci = np.quantile(samples,[.025,.975]).round(4).tolist()
        contrasts[key] = dict(n=sum(map(len,groups.values())), families=len(vals),
                              mean=float(vals.mean()),ci95=ci)
    return dict(pairs=len(rows),families=len(families),counts=dict(counts),
                fixed_dose_response={k:float(np.mean(v)) for k,v in gains.items()},
                contrasts=contrasts)
