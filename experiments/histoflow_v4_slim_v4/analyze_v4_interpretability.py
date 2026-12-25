#!/usr/bin/env python3
"""White-Box Interpretability & Visualization Suite for HistoFlow v4-Slim v4 (D4_28d, beta=2.5, EMA, pull_l2)."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

ROOT = Path("/home/jingyue/icml2027/projects/steering-agent")
CODE = ROOT / "experiments" / "histoflow_v4_slim_v4"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from flow_v4_slim import HistoFlowV4SlimV4, compute_relative_event_scores
from run_v4_slim import evaluate_scores, get_tier


FEATURE_NAMES = [
    # dyn_v2[0:5] - Surprisal / NLL
    "nll_mean", "nll_p90", "nll_max", "nll_rel_med", "nll_delta_prev",
    # dyn_v2[5:12] - KV & Residual Alignment
    "kv_sim_mean", "kv_sim_top4", "kv_sim_layer_diff", "key_norm_rel", "val_norm_rel",
    "emb_early_sim_u", "emb_late_diff_u",
    # f_r1_3[0:4] - Predictive Entropy
    "ent_mean", "ent_p90", "ent_rel_med", "ent_delta_prev",
    # f_r1_3[4:7] - Top-k NLL Needle
    "needle_div", "needle_ratio", "needle_late_sim",
    # f_r1_3[7:11] - Exact Q_last . K_i Attention Routing
    "qk_attn_mean", "qk_attn_layer_diff", "qk_attn_max_head", "qk_attn_entropy",
    # f_r3_5[0:5] - Cross-Layer Residual Acceleration & Curvature
    "res_acc_mean", "res_acc_max", "res_acc_late_ratio", "res_curvature", "res_acc_rel_med",
]

FEATURE_GROUPS = [
    ("Surprisal / NLL",         list(range(0, 5)),   "#D95F02"),
    ("KV & Emb Alignment",      list(range(5, 12)),  "#1B9E77"),
    ("Predictive Entropy",      list(range(12, 16)), "#7570B3"),
    ("Top-k NLL Needle",        list(range(16, 19)), "#E7298A"),
    ("QK Attention Routing",    list(range(19, 23)), "#2B8CBE"),
    ("Cross-Layer Accel/Curv",  list(range(23, 28)), "#66A61E"),
]

FEAT_TO_COLOR = {}
for gname, idxs, col in FEATURE_GROUPS:
    for idx in idxs:
        FEAT_TO_COLOR[idx] = col

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.8,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})


def fit_and_inspect(cache_path: Path, device: str = "cuda") -> Dict[str, Any]:
    cache = dict(np.load(cache_path, allow_pickle=True))
    tr_pfx = "tr" if "tr_base_v2" in cache else "fit"
    te_pfx = "te" if "te_base_v2" in cache else "test"

    x_tr = get_tier(cache, tr_pfx, "D4_28d_whitebox_phys")
    x_cal = get_tier(cache, "cal", "D4_28d_whitebox_phys")
    x_te = get_tier(cache, te_pfx, "D4_28d_whitebox_phys")
    cc_tr = cache[f"{tr_pfx}_ctx_current"].astype(np.float32)
    cc_cal = cache["cal_ctx_current"].astype(np.float32)
    cc_te = cache[f"{te_pfx}_ctx_current"].astype(np.float32)

    tk_cal = [str(x) for x in cache["cal_traj_keys"].tolist()]
    tk_te = [str(x) for x in cache[f"{te_pfx}_traj_keys"].tolist()]
    y_te = cache[f"{te_pfx}_labels"].astype(np.int32)
    sids_te = [str(x) for x in cache[f"{te_pfx}_sample_ids"].tolist()]
    views_te = [str(x) for x in cache[f"{te_pfx}_views"].tolist()]
    ptypes_te = [str(x) for x in cache[f"{te_pfx}_pollution_types"].tolist()]

    det = HistoFlowV4SlimV4(
        b_dim=x_tr.shape[1], c_dim=cc_tr.shape[1],
        t_train_alpha=2.5, ema_decay=0.995, shrinkage=0.15,
        epochs=140, seed=42, device=device,
    )
    det.fit(x_tr, c_clean=cc_tr)
    cal_a, cal_p = det.extract_residuals(x_cal, c=cc_cal)
    te_a, te_p = det.extract_residuals(x_te, c=cc_te)

    cal_sc = det.score_from_residuals(cal_a, cal_p, score_mode="pull_l2")
    te_sc = det.score_from_residuals(te_a, te_p, score_mode="pull_l2")
    det.fit_conformal(cal_sc, tk_cal, modes=("raw_max", "soft_margin"))

    # Standardized signed pull vector z_pull in R^{N x 28}: positive/negative direction preserved!
    assert det.pull_mean is not None and det.pull_mad is not None
    z_pull = (te_p - det.pull_mean[None, :]) / det.pull_mad[None, :]  # [N, 28]
    energy = z_pull ** 2  # per-coordinate contribution to pull_l2^2

    # Leave-one-feature-group-out ablation (zeroing each group's z_pull energy at inference)
    base_cp_sm = evaluate_scores(te_sc, y_te, tk_te, sids_te, views_te, ptypes_te, agg_mode="soft_margin", conformal_det=det)
    base_raw = evaluate_scores(te_sc, y_te, tk_te, sids_te, views_te, ptypes_te, agg_mode="raw_max", conformal_det=det)

    group_ablation = {}
    for gname, idxs, _ in FEATURE_GROUPS:
        mask_keep = np.ones(28, dtype=bool)
        mask_keep[idxs] = False
        sc_wo = np.sqrt(energy[:, mask_keep].sum(axis=1) + 1e-8).astype(np.float32)
        ev_sm = evaluate_scores(sc_wo, y_te, tk_te, sids_te, views_te, ptypes_te, agg_mode="soft_margin")
        ev_raw = evaluate_scores(sc_wo, y_te, tk_te, sids_te, views_te, ptypes_te, agg_mode="raw_max")
        group_ablation[gname] = {
            "delta_ev_auc_sm": (ev_sm["event_auroc"] - base_cp_sm["event_auroc"]) * 100.0,
            "delta_tr_auc_sm": (ev_sm["traj_auroc"] - base_cp_sm["traj_auroc"]) * 100.0,
            "delta_tr_auc_raw": (ev_raw["traj_auroc"] - base_raw["traj_auroc"]) * 100.0,
            "delta_hit1_raw": (ev_raw["hit1"] - base_raw["hit1"]) * 100.0,
        }

    # Conformal threshold at alpha=0.10
    cal_sm = det.cal_traj_scores["soft_margin"]
    cal_raw = det.cal_traj_scores["raw_max"]
    thr_sm = float(np.quantile(cal_sm, 0.90))
    thr_raw = float(np.quantile(cal_raw, 0.90))

    return {
        "det": det,
        "te_sc": te_sc,
        "z_pull": z_pull,
        "energy": energy,
        "y_te": y_te,
        "tk_te": tk_te,
        "sids_te": sids_te,
        "views_te": views_te,
        "ptypes_te": ptypes_te,
        "metrics_sm": base_cp_sm,
        "metrics_raw": base_raw,
        "group_ablation": group_ablation,
        "thr_sm": thr_sm,
        "thr_raw": thr_raw,
    }


def make_fig1(cp_llama: Dict[str, Any], cp_qwen: Dict[str, Any], out_path: Path) -> Dict[str, Any]:
    """Fig 1: Top-12 Physical White-Box Features (Pull Energy + Signed Direction for Wrong vs Insufficient)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), gridspec_kw={"width_ratios": [1.15, 1.0]})
    summary = {}

    for row_i, (label, data) in enumerate([("Llama-3.2-3B-Instruct (ContextPollute)", cp_llama), ("Qwen3-4B (ContextPollute)", cp_qwen)]):
        y = data["y_te"]
        views = np.array(data["views_te"])
        ptypes = np.array(data["ptypes_te"])
        z_p = data["z_pull"]
        en = data["energy"]

        m_clean = (views == "clean")
        m_wrong = (y == 1) & (ptypes == "wrong")
        m_insuf = (y == 1) & (ptypes == "insufficient")
        m_poll = (y == 1)

        # Excess energy over clean baseline
        en_excess_all = en[m_poll].mean(axis=0) - en[m_clean].mean(axis=0)
        en_excess_wrong = en[m_wrong].mean(axis=0) - en[m_clean].mean(axis=0)
        en_excess_insuf = en[m_insuf].mean(axis=0) - en[m_clean].mean(axis=0)

        top_idx = np.argsort(-en_excess_all)[:12][::-1]
        names = [FEATURE_NAMES[i] for i in top_idx]
        y_pos = np.arange(len(top_idx))

        # Left: Excess Pull Energy (Wrong vs Insufficient)
        ax = axes[row_i, 0]
        h = 0.36
        ax.barh(y_pos + h / 2, en_excess_wrong[top_idx], height=h, color="#D95F02", alpha=0.88, label="Wrong pollution (y=1)")
        ax.barh(y_pos - h / 2, en_excess_insuf[top_idx], height=h, color="#2B8CBE", alpha=0.88, label="Insufficient pollution (y=1)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontweight="medium")
        for tick, fi in zip(ax.get_yticklabels(), top_idx):
            tick.set_color(FEAT_TO_COLOR[fi])
        ax.set_xlabel("Excess Pull Energy  E[(z_pull)^2 | polluted] - E[(z_pull)^2 | clean]")
        ax.set_title(f"{label} — Top-12 White-Box Feature Energy")
        ax.legend(loc="lower right", frameon=True)

        # Right: Signed Expected Pull Direction (Wrong vs Insufficient vs Clean)
        ax2 = axes[row_i, 1]
        mu_w = z_p[m_wrong].mean(axis=0)[top_idx]
        mu_i = z_p[m_insuf].mean(axis=0)[top_idx]
        mu_c = z_p[m_clean].mean(axis=0)[top_idx]
        ax2.axvline(0.0, color="#333333", linewidth=1.1, linestyle="-")
        ax2.barh(y_pos + h / 2, mu_w, height=h, color="#D95F02", alpha=0.88, label="Wrong (signed pull)")
        ax2.barh(y_pos - h / 2, mu_i, height=h, color="#2B8CBE", alpha=0.88, label="Insufficient (signed pull)")
        ax2.scatter(mu_c, y_pos, color="#1B9E77", s=26, zorder=5, label="Clean mean (~0)")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([""] * len(top_idx))
        ax2.set_xlabel("Mean Standardized Signed Pull  E[e_bar_q / MAD_q]")
        ax2.set_title(f"{label} — Signed Manifold Pull Direction")
        ax2.legend(loc="lower right", frameon=True)

        summary[label] = {
            "top8_features": [
                {
                    "name": FEATURE_NAMES[int(i)],
                    "excess_energy_all": round(float(en_excess_all[i]), 3),
                    "excess_energy_wrong": round(float(en_excess_wrong[i]), 3),
                    "excess_energy_insuf": round(float(en_excess_insuf[i]), 3),
                    "signed_pull_wrong": round(float(z_p[m_wrong, i].mean()), 3),
                    "signed_pull_insuf": round(float(z_p[m_insuf, i].mean()), 3),
                }
                for i in np.argsort(-en_excess_all)[:8]
            ]
        }

    # Add group color legend at bottom
    handles = [plt.Line2D([0], [0], color=col, lw=6, label=gname) for gname, _, col in FEATURE_GROUPS]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=True, title="Feature Label Color = White-Box Physical Group", bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("HistoFlow v4-Slim v4 (D4_28d, pull_l2): Physical Feature Attribution & Signed Pull Fingerprint", fontsize=13.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return summary


def make_fig2(cp_llama: Dict[str, Any], cp_qwen: Dict[str, Any], out_path: Path) -> None:
    """Fig 2: 2D PCA of Signed Pull Space + Split Conformal Trajectory Score Distributions."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    rng = np.random.default_rng(42)

    for col_i, (name, data) in enumerate([("Llama-3.2-3B-Instruct", cp_llama), ("Qwen3-4B", cp_qwen)]):
        z_p = np.clip(data["z_pull"], -12.0, 12.0)
        y = data["y_te"]
        views = np.array(data["views_te"])
        ptypes = np.array(data["ptypes_te"])

        m_clean = (views == "clean")
        m_wrong = (y == 1) & (ptypes == "wrong")
        m_insuf = (y == 1) & (ptypes == "insufficient")

        pca = PCA(n_components=2, random_state=42)
        # Fit PCA on balanced subset (clean + polluted) to reveal separation geometry
        idx_c = rng.choice(np.where(m_clean)[0], size=min(1200, int(m_clean.sum())), replace=False)
        idx_w = np.where(m_wrong)[0]
        idx_i = np.where(m_insuf)[0]
        all_idx = np.concatenate([idx_c, idx_w, idx_i])
        proj = pca.fit_transform(z_p[all_idx])
        nc, nw = len(idx_c), len(idx_w)

        ax = axes[0, col_i]
        ax.scatter(proj[:nc, 0], proj[:nc, 1], s=10, alpha=0.28, color="#1B9E77", label=f"Clean events (n={nc})")
        ax.scatter(proj[nc:nc+nw, 0], proj[nc:nc+nw, 1], s=22, alpha=0.72, color="#D95F02", marker="^", label=f"Wrong polluted (n={nw})")
        ax.scatter(proj[nc+nw:, 0], proj[nc+nw:, 1], s=22, alpha=0.72, color="#2B8CBE", marker="o", label=f"Insufficient polluted (n={len(idx_i)})")
        ax.scatter([0], [0], color="black", s=70, marker="x", lw=2, zorder=6, label="Clean manifold origin")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
        ax.set_title(f"{name} — Signed Manifold Pull Space (PCA)")
        ax.legend(loc="upper right", frameon=True, markerscale=1.2)

        # Bottom: Trajectory soft_margin score distribution + conformal threshold
        ax2 = axes[1, col_i]
        rel = compute_relative_event_scores(data["te_sc"], data["tk_te"], mode="soft_margin")
        traj_max: Dict[Tuple[str, str], Tuple[float, str]] = {}
        for sv, sid, vw, pt in zip(rel, data["sids_te"], data["views_te"], data["ptypes_te"]):
            k = (sid, vw)
            if k not in traj_max or sv > traj_max[k][0]:
                traj_max[k] = (float(sv), pt)
        s_cl = np.array([v[0] for (_, vw), v in traj_max.items() if vw == "clean"])
        s_wr = np.array([v[0] for (_, vw), v in traj_max.items() if vw == "polluted" and v[1] == "wrong"])
        s_in = np.array([v[0] for (_, vw), v in traj_max.items() if vw == "polluted" and v[1] == "insufficient"])

        hi = float(np.percentile(np.concatenate([s_cl, s_wr, s_in]), 98.5))
        lo = float(np.percentile(np.concatenate([s_cl, s_wr, s_in]), 0.5))
        bins = np.linspace(lo, hi, 38)
        ax2.hist(np.clip(s_cl, lo, hi), bins=bins, density=True, alpha=0.45, color="#1B9E77", label=f"Clean trajs (n={len(s_cl)})")
        ax2.hist(np.clip(s_wr, lo, hi), bins=bins, density=True, alpha=0.45, color="#D95F02", label=f"Wrong trajs (n={len(s_wr)})")
        ax2.hist(np.clip(s_in, lo, hi), bins=bins, density=True, alpha=0.45, color="#2B8CBE", label=f"Insufficient trajs (n={len(s_in)})")
        thr = data["thr_sm"]
        m_sm = data["metrics_sm"]
        ax2.axvline(thr, color="#B2182B", lw=2.2, ls="--", label=f"Conformal α=0.10 thr={thr:.2f}\n(FPR={m_sm['conformal_clean_fpr']*100:.1f}%, TPR={m_sm['conformal_poll_tpr']*100:.1f}%)")
        ax2.set_xlabel("Trajectory Anomaly Score (pull_l2 + soft_margin)")
        ax2.set_ylabel("Density")
        ax2.set_title(f"{name} — Trajectory Score Separation (TrAUC={m_sm['traj_auroc']*100:.2f}%, T10={m_sm['tpr_at_10fpr']*100:.1f}%)")
        ax2.legend(loc="upper right", frameon=True)

    fig.suptitle("Signed Manifold Pull Geometry & Split Conformal Decision Boundary (ContextPollute OOD600)", fontsize=13.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_fig3(all_runs: Dict[str, Dict[str, Any]], out_path: Path) -> Dict[str, Any]:
    """Fig 3: Cross-Model x Cross-Benchmark Physical Group Contribution Heatmap + Leave-One-Group-Out Ablation."""
    keys = [
        ("Llama-3.2\nCP", "cp_llama"), ("Qwen3-4B\nCP", "cp_qwen"), ("Gemma-2-2B\nCP", "cp_gemma"),
        ("Llama-3.2\nBFCL", "bf_llama"), ("Qwen3-4B\nBFCL", "bf_qwen"), ("Gemma-2-2B\nBFCL", "bf_gemma"),
    ]
    gnames = [g[0] for g in FEATURE_GROUPS]
    mat_share = np.zeros((len(gnames), len(keys)), dtype=np.float64)
    mat_drop = np.zeros((len(gnames), len(keys)), dtype=np.float64)

    for j, (_, k) in enumerate(keys):
        d = all_runs[k]
        y = d["y_te"]
        views = np.array(d["views_te"])
        en = d["energy"]
        ex = np.maximum(en[y == 1].mean(axis=0) - en[views == "clean"].mean(axis=0), 0.0)
        tot = max(float(ex.sum()), 1e-8)
        for i, (gname, idxs, _) in enumerate(FEATURE_GROUPS):
            mat_share[i, j] = 100.0 * float(ex[idxs].sum()) / tot
            # Use TrAUC drop (sm for CP, raw for BFCL)
            drop_key = "delta_tr_auc_sm" if k.startswith("cp_") else "delta_tr_auc_raw"
            mat_drop[i, j] = d["group_ablation"][gname][drop_key]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))

    im0 = axes[0].imshow(mat_share, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(50.0, mat_share.max()))
    axes[0].set_xticks(range(len(keys)))
    axes[0].set_xticklabels([k[0] for k in keys])
    axes[0].set_yticks(range(len(gnames)))
    axes[0].set_yticklabels(gnames, fontweight="medium")
    axes[0].axvline(2.5, color="black", lw=2.0)
    axes[0].set_title("Share of Excess Pull Energy (%) by Physical Group")
    for i in range(len(gnames)):
        for j in range(len(keys)):
            v = mat_share[i, j]
            axes[0].text(j, i, f"{v:.1f}%", ha="center", va="center", color="white" if v > 32 else "black", fontsize=9, fontweight="bold")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="% of Excess Pull Energy")

    vmax_d = max(5.0, float(np.abs(mat_drop).max()))
    im1 = axes[1].imshow(mat_drop, cmap="RdBu", aspect="auto", vmin=-vmax_d, vmax=vmax_d)
    axes[1].set_xticks(range(len(keys)))
    axes[1].set_xticklabels([k[0] for k in keys])
    axes[1].set_yticks(range(len(gnames)))
    axes[1].set_yticklabels([""] * len(gnames))
    axes[1].axvline(2.5, color="black", lw=2.0)
    axes[1].set_title("Leave-One-Group-Out ΔTrAUC (pp) — Negative = Group Is Essential")
    for i in range(len(gnames)):
        for j in range(len(keys)):
            v = mat_drop[i, j]
            axes[1].text(j, i, f"{v:+.1f}", ha="center", va="center", color="white" if abs(v) > 0.55 * vmax_d else "black", fontsize=9, fontweight="bold")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="ΔTrAUC (pp) when group ablated")

    fig.suptitle("Mechanistic Decomposition Across 3 Models × 2 Benchmarks (ContextPollute vs BFCL Multi-Turn)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    return {
        "group_energy_share_pct": {keys[j][1]: {gnames[i]: round(float(mat_share[i, j]), 2) for i in range(len(gnames))} for j in range(len(keys))},
        "group_logo_delta_trauc_pp": {keys[j][1]: {gnames[i]: round(float(mat_drop[i, j]), 2) for i in range(len(gnames))} for j in range(len(keys))},
    }


def _pick_case(data: Dict[str, Any], ptype: str) -> Dict[str, Any]:
    """Pick a representative correctly localized trajectory (Hit@1=1, clear margin)."""
    by_sid: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"clean": [], "polluted": []})
    for idx, (sid, vw) in enumerate(zip(data["sids_te"], data["views_te"])):
        by_sid[sid][vw].append(idx)

    best = None
    best_score = -1e9
    for sid, d in by_sid.items():
        if not d["clean"] or not d["polluted"]:
            continue
        p_idx = d["polluted"]
        c_idx = d["clean"]
        if len(p_idx) < 4 or len(p_idx) > 40:
            continue
        pts = set(data["ptypes_te"][i] for i in p_idx)
        if ptype not in pts:
            continue
        ys = data["y_te"][p_idx]
        if ys.sum() < 1:
            continue
        scs = data["te_sc"][p_idx]
        top_pos = int(np.argmax(scs))
        if ys[top_pos] != 1:
            continue
        gap = float(scs[top_pos] - np.median(scs)) - float(np.max(data["te_sc"][c_idx]) - np.median(data["te_sc"][c_idx]))
        # Slightly prefer compact trajectories (8..20 events) for crisp visualization
        len_bonus = 2.0 if (8 <= len(p_idx) <= 20) else 0.0
        sc_rank = gap + len_bonus
        if sc_rank > best_score:
            best_score = sc_rank
            best = {
                "sid": sid,
                "p_idx": p_idx,
                "c_idx": c_idx,
                "bad_pos": top_pos,
                "gt_positions": [int(x) for x in np.where(ys == 1)[0]],
                "ptype": ptype,
            }
    assert best is not None, f"No Hit@1=1 case found for ptype={ptype}"
    return best


def make_fig4(cp_llama: Dict[str, Any], bf_llama: Dict[str, Any], out_path: Path) -> Dict[str, Any]:
    """Fig 4: Event-Level Case Study Timelines + Per-Event Attribution Heatmaps (3 real trajectories)."""
    cases = [
        ("ContextPollute — Wrong Pollution (Llama-3.2-3B)", cp_llama, _pick_case(cp_llama, "wrong")),
        ("ContextPollute — Insufficient Pollution (Llama-3.2-3B)", cp_llama, _pick_case(cp_llama, "insufficient")),
        ("BFCL Multi-Turn — Polluted Tool Turn (Llama-3.2-3B)", bf_llama, _pick_case(bf_llama, "wrong")),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.2), gridspec_kw={"height_ratios": [1.0, 1.15]})
    case_meta = {}
    for col_i, (title, data, c) in enumerate(cases):
        p_idx, c_idx, bad = c["p_idx"], c["c_idx"], c["bad_pos"]
        sc_p = data["te_sc"][p_idx]
        sc_c = data["te_sc"][c_idx]
        x_p = np.arange(len(sc_p))
        x_c = np.arange(len(sc_c))

        # Top: Timeline
        ax = axes[0, col_i]
        ax.plot(x_c, sc_c, "-o", color="#1B9E77", lw=2.0, ms=5, alpha=0.85, label="Clean view")
        ax.plot(x_p, sc_p, "-s", color="#D95F02", lw=2.2, ms=5.5, alpha=0.92, label="Polluted view")
        ax.scatter([bad], [sc_p[bad]], color="#B2182B", s=130, zorder=6, edgecolor="white", lw=1.5, label=f"GT polluted event (t={bad})")
        ax.axvspan(bad - 0.35, bad + 0.35, color="#B2182B", alpha=0.12)
        ax.set_xlabel("Event Index in Trajectory")
        ax.set_ylabel("pull_l2 Anomaly Score")
        ax.set_title(f"{title}\n(id={c['sid'][:28]})", fontsize=10.2)
        ax.legend(loc="upper left", frameon=True, fontsize=8.0)

        # Bottom: Top-6 contributing features heatmap across trajectory events
        en_p = data["energy"][p_idx]  # [T, 28]
        top6 = np.argsort(-en_p[bad])[:6]
        hm = np.sqrt(en_p[:, top6]).T  # [6, T] = |z_pull|
        ax2 = axes[1, col_i]
        im = ax2.imshow(hm, cmap="magma", aspect="auto", vmin=0, vmax=max(4.0, float(np.percentile(hm, 98))))
        ax2.set_yticks(range(6))
        ax2.set_yticklabels([FEATURE_NAMES[i] for i in top6], fontsize=8.8, fontweight="medium")
        ax2.set_xticks(range(len(sc_p)))
        ax2.set_xlabel("Event Index (GT Polluted Event Boxed)")
        ax2.set_title("Per-Event |z_pull| Attribution (Top-6 Features)")
        rect = plt.Rectangle((bad - 0.5, -0.5), 1.0, 6.0, fill=False, edgecolor="#00E5FF", lw=2.2)
        ax2.add_patch(rect)
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="|z_pull| (MAD units)")

        case_meta[title] = {
            "sample_id": c["sid"],
            "n_events": len(sc_p),
            "gt_event_idx": bad,
            "gt_score": round(float(sc_p[bad]), 3),
            "traj_median_score": round(float(np.median(sc_p)), 3),
            "top6_features_at_gt": [
                {"feature": FEATURE_NAMES[int(i)], "abs_z_pull": round(float(np.sqrt(en_p[bad, i])), 2), "signed_z_pull": round(float(data["z_pull"][p_idx[bad], i]), 2)}
                for i in top6
            ],
        }

    fig.suptitle("Real Trajectory Event-Level Localization & White-Box Attribution Case Studies", fontsize=13.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return case_meta


def make_fig5(out_path: Path) -> None:
    """Fig 5: v1 -> v2 -> v3 -> v4 Evolution Summary Across All 3 Models (Pure White-Box D4_28d)."""
    versions = ["v1\n(single_point)", "v2\n(robust+clip)", "v3\n(β2.5+l2_ex)", "v4\n(β2.5+pull_l2)"]
    x = np.arange(len(versions))
    w = 0.25

    # Exact observed D4_28d numbers from v1..v4 runs
    cp_tr = {
        "Qwen3-4B":       [76.58, 87.24, 88.64, 88.80],
        "Llama-3.2-3B":   [81.53, 85.12, 91.33, 90.85],
        "gemma-2-2b-it":  [66.57, 65.39, 67.67, 69.54],
    }
    cp_t10 = {
        "Qwen3-4B":       [35.17, 58.67, 68.50, 70.17],
        "Llama-3.2-3B":   [47.67, 55.33, 72.50, 72.00],
        "gemma-2-2b-it":  [17.00, 16.50, 18.67, 19.83],
    }
    cp_fpr = {
        "Qwen3-4B":       [21.67, 10.33,  4.83,  5.17],
        "Llama-3.2-3B":   [41.00, 29.17, 18.67, 13.50],
        "gemma-2-2b-it":  [17.17, 14.67, 19.83, 15.67],
    }
    bf_tr = {
        "Qwen3-4B":       [88.74, 82.53, 87.28, 89.48],
        "Llama-3.2-3B":   [90.80, 86.69, 90.53, 92.40],
        "gemma-2-2b-it":  [79.30, 77.64, 84.33, 84.90],
    }

    colors = {"Qwen3-4B": "#2B8CBE", "Llama-3.2-3B": "#D95F02", "gemma-2-2b-it": "#1B9E77"}
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.6))
    panels = [
        (axes[0], cp_tr,  "ContextPollute TrAUC (%)",  55, 98, None),
        (axes[1], cp_t10, "ContextPollute TPR@10 (%)", 10, 82, None),
        (axes[2], cp_fpr, "ContextPollute CleanFPR (%)", 0, 46, 10.0),
        (axes[3], bf_tr,  "BFCL Multi-Turn TrAUC (%)", 70, 96, None),
    ]
    for ax, dmap, title, ylo, yhi, ref in panels:
        for i, (mname, vals) in enumerate(dmap.items()):
            bars = ax.bar(x + (i - 1) * w, vals, width=w, color=colors[mname], alpha=0.88, label=mname)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        if ref is not None:
            ax.axhline(ref, color="#B2182B", ls="--", lw=1.6, label="Target α=10%")
        ax.set_xticks(x)
        ax.set_xticklabels(versions, fontsize=8.3)
        ax.set_ylim(ylo, yhi)
        ax.set_title(title)
    axes[2].legend(loc="upper right", frameon=True, fontsize=8.0)
    fig.suptitle("HistoFlow v4-Slim Evolution (v1 → v4, Pure White-Box D4_28d, ~30K Params, Zero Structural Shortcuts)", fontsize=13.0, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    out_dir = ROOT / "results" / "histoflow_v4_slim_v4" / "interpretability"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "results" / "histoflow_v4_slim" / "caches"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    specs = {
        "cp_llama": cache_dir / "cp_llama32_3b.npz",
        "cp_qwen":  ROOT / "results" / "detector_v3_master_ablation_qwen4b" / "v3_features_cache_qwen4b.npz",
        "cp_gemma": cache_dir / "cp_gemma2_2b_it.npz",
        "bf_llama": cache_dir / "bfcl_mt_llama32_3b.npz",
        "bf_qwen":  cache_dir / "bfcl_mt_qwen3_4b.npz",
        "bf_gemma": cache_dir / "bfcl_mt_gemma2_2b_it.npz",
    }

    runs = {}
    for k, p in specs.items():
        print(f"Running interpretability fit on {k}...", flush=True)
        runs[k] = fit_and_inspect(p, device=device)

    s1 = make_fig1(runs["cp_llama"], runs["cp_qwen"], out_dir / "fig1_feature_group_attribution.png")
    make_fig2(runs["cp_llama"], runs["cp_qwen"], out_dir / "fig2_manifold_pull_geometry.png")
    s3 = make_fig3(runs, out_dir / "fig3_cross_model_and_benchmark_mechanism.png")
    s4 = make_fig4(runs["cp_llama"], runs["bf_llama"], out_dir / "fig4_case_study_timelines.png")
    make_fig5(out_dir / "fig5_evolution_v1_to_v4.png")

    summary = {
        "fig1_top_features": s1,
        "fig3_group_mechanism": s3,
        "fig4_case_studies": s4,
    }
    (out_dir / "interpretability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"ALL_INTERP_DONE -> {out_dir}")


if __name__ == "__main__":
    main()
