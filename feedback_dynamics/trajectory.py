"""Study 1: Sub-layer sawtooth trajectory, (B, S) decomposition, and (alpha, beta, G) gain fitting.

Convention:
- Every pair consists of two opposite requests on the same history:
  obs_early (gold = early event A, foil = late event B)
  obs_late  (gold = late event B, foil = early event A)
- We unify the logit axis per history so that:
  D_l = z_l(late) - z_l(early)
  Thus D_l > 0 always means the residual leans toward the LATE record (B),
  and D_l < 0 means it leans toward the EARLY record (A).
- Across the paired requests:
  B_l = 0.5 * (D_l^(q_early) + D_l^(q_late))  -> shared / order-bias component
  S_l = 0.5 * (D_l^(q_late)  - D_l^(q_early)) -> request-specific signal component (>0 is correct)
"""

from __future__ import annotations

from contextlib import ExitStack
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from pollution_intervene import hook
from recovery.intervene import eligible, locations, observe, replay_check
from retention.observe import score


def logit_axis_late_minus_early(obs, side: int) -> Tuple[torch.Tensor, float]:
    """Return unscaled logit axis (w_late - w_early) * norm_weight in float32.

    side == 0: obs asks for EARLY event, so obs.pair = (early_tok, late_tok).
    side == 1: obs asks for LATE event,  so obs.pair = (late_tok, early_tok).
    """
    ctx = obs.ctx
    norm_w = ctx.model.model.norm.weight.detach().float()
    emb = ctx.model.get_output_embeddings().weight[list(obs.pair)].detach().float()
    if side == 0:
        # pair = (early, late) -> late - early = emb[1] - emb[0]
        diff = emb[1] - emb[0]
    else:
        # pair = (late, early) -> late - early = emb[0] - emb[1]
        diff = emb[0] - emb[1]
    return diff * norm_w, float(ctx.model.config.rms_norm_eps)


def observable(ctx, y, ref_scale, pre, attn, mlp, layers):
    """Two-pass features. This axis needs an untreated final prediction."""
    norm = ctx.model.model.norm
    # Label-free axis for Study 3 Flow Matching: top-1 minus top-2 candidate logit
    # from the model's own final logits (observable at inference time without gold).
    top2_vals, top2_idx = torch.topk(y.float(), k=2)
    emb_top2 = ctx.model.get_output_embeddings().weight[top2_idx.tolist()].detach().float()
    obs_axis = (emb_top2[0] - emb_top2[1]) * norm.weight.detach().float() * ref_scale

    layer_features = []
    for j in layers:
        h_j, a_j, m_j = pre[j], attn[j], mlp[j]
        # Label-free observable features along model's own top1-top2 margin axis
        m_pre = float(h_j @ obs_axis)
        dm_a = float(a_j @ obs_axis)
        dm_m = float(m_j @ obs_axis)
        m_pa = m_pre + dm_a
        m_pm = m_pa + dm_m

        a_norm = float(a_j.norm())
        m_norm = float(m_j.norm())
        cos_am = float((a_j @ m_j) / max(a_norm * m_norm, 1e-12))
        opp_ratio = float((-dm_a * dm_m) / (abs(dm_a) * abs(dm_m) + 1e-6))
        net_gain = float((m_pm - m_pre) / (abs(m_pre) + 1.0))
        norm_ratio = float(m_norm / (a_norm + 1e-6))

        layer_features.append(
            [
                abs(m_pre),
                dm_a,
                dm_m,
                opp_ratio,
                net_gain,
                a_norm,
                m_norm,
                cos_am,
                norm_ratio,
                abs(m_pa),
            ]
        )

    return layer_features


def observable_transitions(ctx, y, ref_scale, pre, attn, mlp, layers):
    """Signed label-free sub-layer transition features along top-1 minus top-2 axis.

    Preserves signed (m_pre, dm_a, m_pa, dm_m, m_pm) so ConditionalFeedbackFlowModel
    can model p(dD_l^A | D_l) and p(dD_l^M | D_l^A, dD_l^A) without gold leakage.
    Also returns scalar final top2_margin for the mandatory logit-margin baseline.
    """
    norm = ctx.model.model.norm
    top2_vals, top2_idx = torch.topk(y.float(), k=2)
    top2_margin = float(top2_vals[0] - top2_vals[1])
    emb_top2 = ctx.model.get_output_embeddings().weight[top2_idx.tolist()].detach().float()
    obs_axis = (emb_top2[0] - emb_top2[1]) * norm.weight.detach().float() * ref_scale

    signed_features = []
    for j in layers:
        h_j, a_j, m_j = pre[j], attn[j], mlp[j]
        m_pre = float(h_j @ obs_axis)
        dm_a = float(a_j @ obs_axis)
        dm_m = float(m_j @ obs_axis)
        m_pa = m_pre + dm_a
        m_pm = m_pa + dm_m

        a_norm = float(a_j.norm())
        m_norm = float(m_j.norm())
        cos_am = float((a_j @ m_j) / max(a_norm * m_norm, 1e-12))
        opp_ratio = float((-dm_a * dm_m) / (abs(dm_a) * abs(dm_m) + 1e-6))
        net_gain = float((m_pm - m_pre) / (abs(m_pre) + 1.0))
        norm_ratio = float(m_norm / (a_norm + 1e-6))

        signed_features.append(
            [
                m_pre,      # 0: signed D_l
                dm_a,       # 1: signed dD_l^A
                m_pa,       # 2: signed D_l^A
                dm_m,       # 3: signed dD_l^M
                m_pm,       # 4: signed D_{l+1}
                a_norm,     # 5: ||a_l||
                m_norm,     # 6: ||m_l||
                cos_am,     # 7: cos(a_l, m_l)
                opp_ratio,  # 8: opposing sign ratio
                net_gain,   # 9: relative net gain
                norm_ratio, # 10: ||m_l|| / ||a_l||
            ]
        )
    return signed_features, top2_margin


def trace_sublayers(obs, side: int) -> dict:
    """Record exact pre-block, post-Attn, and post-MLP states across all layers.

    Also computes label-free observable feedback features x_l (using only the
    unsigned top-2 logit margin direction of the current state, never gold/foil
    identity) so Study 3 Flow Matching has zero label leakage.
    """
    obs.position()
    ctx = obs.ctx
    blocks = ctx.blocks
    n_layers = len(blocks)
    norm = ctx.model.model.norm

    raw_pre: Dict[int, torch.Tensor] = {}
    raw_attn: Dict[int, torch.Tensor] = {}
    raw_mlp: Dict[int, torch.Tensor] = {}
    raw_end: Dict[str, torch.Tensor] = {}

    with ExitStack() as stack:

        def grab_end(mod, args):
            raw_end["h"] = args[0][0, -1].float().clone()

        stack.callback(norm.register_forward_pre_hook(grab_end).remove)

        for j, block in enumerate(blocks):

            def save_pre(mod, args, j=j):
                raw_pre[j] = args[0][0, -1].float().clone()

            def save_a(mod, args, out, j=j):
                raw_attn[j] = out[0][0, -1].float().clone()

            def save_m(mod, args, out, j=j):
                raw_mlp[j] = out[0, -1].float().clone()

            stack.callback(block.register_forward_pre_hook(save_pre).remove)
            stack.enter_context(hook(block.self_attn, save_a))
            stack.enter_context(hook(block.mlp, save_m))

        y = obs.step(output_attentions=True).logits[0, -1]

    replay_check(obs, score(ctx, y, obs.pair))

    axis_unscaled, eps = logit_axis_late_minus_early(obs, side)
    h_end = raw_end["h"]
    ref_scale = float((h_end.square().mean() + eps).rsqrt())
    axis = axis_unscaled * ref_scale

    D_pre: List[float] = []
    D_post_a: List[float] = []
    D_post_m: List[float] = []
    dD_a: List[float] = []
    dD_m: List[float] = []
    layer_features: List[List[float]] = []

    for j in range(n_layers):
        h_j = raw_pre[j]
        a_j = raw_attn[j]
        m_j = raw_mlp[j]
        h_a = h_j + a_j
        h_next = h_a + m_j

        d_pre = float(h_j @ axis)
        da = float(a_j @ axis)
        dm = float(m_j @ axis)
        d_pa = d_pre + da
        d_pm = d_pa + dm

        D_pre.append(d_pre)
        D_post_a.append(d_pa)
        D_post_m.append(d_pm)
        dD_a.append(da)
        dD_m.append(dm)

    layer_features = observable(ctx, y, ref_scale, raw_pre, raw_attn, raw_mlp, range(n_layers))
    obs_signed, top2_margin = observable_transitions(ctx, y, ref_scale, raw_pre, raw_attn, raw_mlp, range(n_layers))
    final_D = float(h_end @ axis)
    signed_margin = float(obs.r["margin"]) * (-1.0 if side == 0 else 1.0)
    return {
        "side": side,
        "choice": obs.r["choice"],
        "margin": float(obs.r["margin"]),
        "signed_late_margin": signed_margin,
        "final_D": final_D,
        "accounting_error": max(abs(x-y) for x,y in zip(D_post_m,D_pre[1:]+[final_D])),
        "ref_scale": ref_scale,
        "D_pre": D_pre,
        "D_post_a": D_post_a,
        "D_post_m": D_post_m,
        "dD_a": dD_a,
        "dD_m": dD_m,
        "obs_features": layer_features,
        "obs_signed": obs_signed,
        "top2_margin": top2_margin,
    }


def classify_pair_outcome(pair_base: Sequence[dict]) -> str:
    c0, c1 = pair_base[0]["choice"], pair_base[1]["choice"]
    if c0 == "correct" and c1 == "correct":
        return "both_correct"
    if c0 == "foil" and c1 == "correct":
        return "both_late"
    if c0 == "correct" and c1 == "foil":
        return "both_early"
    if c0 == "foil" and c1 == "foil":
        return "both_swapped"
    return "other"


def decompose_pair_trajectory(t0: dict, t1: dict) -> dict:
    """Compute B_l (shared late bias) and S_l (request signal) trajectories."""
    n = len(t0["D_pre"])
    out = {}
    for key in ("D_pre", "D_post_a", "D_post_m", "dD_a", "dD_m"):
        a0 = np.asarray(t0[key], dtype=np.float64)
        a1 = np.asarray(t1[key], dtype=np.float64)
        out["B_" + key] = (0.5 * (a0 + a1)).tolist()
        out["S_" + key] = (0.5 * (a1 - a0)).tolist()
    assert len(out["B_D_pre"]) == n
    return out


def fit_layer_feedback_gains(records: Sequence[dict], layers: Sequence[int]) -> dict:
    """Fit per-layer OLS linear & sign-only feedback models:
    - Attn: dD_a ~ -alpha * D_pre
    - MLP:  dD_m ~ +beta  * D_post_a
    - Loop gain: G_l = (1 + beta_l) * (1 - alpha_l)
    Also fits separately on B (shared bias) and S (request signal), and checks
    whether a linear proportional model beats a sign-only model (R^2 comparison).
    """

    def _fit_1d(x: np.ndarray, y: np.ndarray) -> dict:
        if len(x) < 4 or float(np.dot(x, x)) < 1e-12:
            return {
                "n": int(len(x)),
                "estimable": False,
                "slope": 0.0,
                "intercept": 0.0,
                "r2_linear": 0.0,
                "r2_sign": 0.0,
                "opp_sign_rate": 0.0,
                "mean_x": float(np.mean(x)) if len(x) else 0.0,
                "mean_y": float(np.mean(y)) if len(y) else 0.0,
            }
        # OLS with intercept and through-origin slope
        xm, ym = x - x.mean(), y - y.mean()
        denom = float(np.dot(xm, xm))
        slope = float(np.dot(xm, ym) / denom) if denom > 1e-12 else 0.0
        intercept = float(y.mean() - slope * x.mean())
        y_hat = slope * x + intercept
        ss_tot = float(np.dot(ym, ym))
        ss_res = float(np.sum((y - y_hat) ** 2))
        r2_lin = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

        # Sign-only baseline: y ~ c * sign(x) + b
        sx = np.sign(x)
        sxm = sx - sx.mean()
        s_den = float(np.dot(sxm, sxm))
        s_slope = float(np.dot(sxm, ym) / s_den) if s_den > 1e-12 else 0.0
        s_hat = s_slope * sx + (y.mean() - s_slope * sx.mean())
        r2_sign = 1.0 - float(np.sum((y - s_hat) ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0

        nz = np.abs(x) > 1e-6
        opp = float(np.mean((x[nz] * y[nz]) < 0)) if np.any(nz) else 0.0
        return {
            "n": int(len(x)),
            "estimable": bool(denom > 1e-12),
            "slope": slope,
            "intercept": intercept,
            "r2_linear": r2_lin,
            "r2_sign": r2_sign,
            "opp_sign_rate": opp,
            "mean_x": float(np.mean(x)),
            "mean_y": float(np.mean(y)),
        }

    per_layer = {}
    cum_G_D = 1.0
    cum_G_B = 1.0
    cum_G_S = 1.0

    for j in layers:
        # Pool both individual requests for D
        d_pre, d_pa, da, dm = [], [], [], []
        b_pre, b_pa, dba, dbm = [], [], [], []
        s_pre, s_pa, dsa, dsm = [], [], [], []
        for rec in records:
            if not rec.get("eligible") or "traces" not in rec:
                continue
            for tr in rec["traces"]:
                d_pre.append(tr["D_pre"][j])
                d_pa.append(tr["D_post_a"][j])
                da.append(tr["dD_a"][j])
                dm.append(tr["dD_m"][j])
            dec = rec["decomp"]
            b_pre.append(dec["B_D_pre"][j])
            b_pa.append(dec["B_D_post_a"][j])
            dba.append(dec["B_dD_a"][j])
            dbm.append(dec["B_dD_m"][j])
            s_pre.append(dec["S_D_pre"][j])
            s_pa.append(dec["S_D_post_a"][j])
            dsa.append(dec["S_dD_a"][j])
            dsm.append(dec["S_dD_m"][j])

        fit_Da = _fit_1d(np.asarray(d_pre), np.asarray(da))
        fit_Dm = _fit_1d(np.asarray(d_pa), np.asarray(dm))
        alpha_D = -fit_Da["slope"]
        beta_D = fit_Dm["slope"]
        G_D = (1.0 + beta_D) * (1.0 - alpha_D)

        fit_Ba = _fit_1d(np.asarray(b_pre), np.asarray(dba))
        fit_Bm = _fit_1d(np.asarray(b_pa), np.asarray(dbm))
        alpha_B = -fit_Ba["slope"]
        beta_B = fit_Bm["slope"]
        G_B = (1.0 + beta_B) * (1.0 - alpha_B)

        fit_Sa = _fit_1d(np.asarray(s_pre), np.asarray(dsa))
        fit_Sm = _fit_1d(np.asarray(s_pa), np.asarray(dsm))
        alpha_S = -fit_Sa["slope"]
        beta_S = fit_Sm["slope"]
        G_S = (1.0 + beta_S) * (1.0 - alpha_S)

        cum_G_D *= G_D
        cum_G_B *= G_B
        cum_G_S *= G_S

        for key, attn_fit, mlp_fit in (("D",fit_Da,fit_Dm),("B",fit_Ba,fit_Bm),("S",fit_Sa,fit_Sm)):
            if not (attn_fit["estimable"] and mlp_fit["estimable"]):
                if key == "D":
                    cum_G_D = G_D = float("nan")
                elif key == "B":
                    cum_G_B = G_B = float("nan")
                else:
                    cum_G_S = G_S = float("nan")
        per_layer[str(j)] = {
            "D": {"alpha": alpha_D, "beta": beta_D, "G": G_D, "attn": fit_Da, "mlp": fit_Dm},
            "B": {"alpha": alpha_B, "beta": beta_B, "G": G_B, "attn": fit_Ba, "mlp": fit_Bm},
            "S": {"alpha": alpha_S, "beta": beta_S, "G": G_S, "attn": fit_Sa, "mlp": fit_Sm},
        }

    # Check opposite-sign & MLP-overwhelm counts across the band
    band_stats = {"n_requests": 0, "attn_opposes_D": 0, "mlp_reinforces_D": 0, "mlp_exceeds_attn": 0}
    for rec in records:
        if not rec.get("eligible") or "traces" not in rec:
            continue
        for tr in rec["traces"]:
            d0 = tr["D_pre"][layers[0]]
            if abs(d0) < 1e-6:
                continue
            sum_a = sum(tr["dD_a"][j] for j in layers)
            sum_m = sum(tr["dD_m"][j] for j in layers)
            band_stats["n_requests"] += 1
            a_opp = (d0 * sum_a) < 0
            m_reinf = (d0 * sum_m) > 0
            if a_opp:
                band_stats["attn_opposes_D"] += 1
            if m_reinf:
                band_stats["mlp_reinforces_D"] += 1
            if a_opp and m_reinf and abs(sum_m) > abs(sum_a):
                band_stats["mlp_exceeds_attn"] += 1

    return {
        "layers": list(layers),
        "cum_G_D": float(cum_G_D),
        "cum_G_B": float(cum_G_B),
        "cum_G_S": float(cum_G_S),
        "band_stats": band_stats,
        "per_layer": per_layer,
    }


def evaluate_trajectory_batch(ctx, prepared, p: int, layouts: Sequence[str] = ("wide", "back")) -> List[dict]:
    """Run Study 1 trajectory tracing for all cells in one seed."""
    from controlprobe.design import CELLS

    cut, data = prepared[0], prepared[1]
    rows_out: List[dict] = []
    for layout in layouts:
        for cell in CELLS:
            ab = data[(layout, *cell)]
            meta = dict(ab[0][0])
            entry = {
                "layout": layout,
                "cell": list(cell),
                "meta": {
                    k: meta[k]
                    for k in ("family", "schema", "o", "v", "alt", "layout", "history", "gold", "foil", "source", "semantic")
                    if k in meta
                },
                "eligible": False,
            }
            if ctx is None:
                rows_out.append(entry)
                continue
            ctx.start(ab[0][1], cut)
            pair = observe(ctx, ab, p)
            ok = eligible(pair)
            entry["eligible"] = ok
            entry["base"] = [x.r for x in pair]
            entry["outcome"] = classify_pair_outcome(entry["base"])
            if ok:
                t0 = trace_sublayers(pair[0], side=0)
                t1 = trace_sublayers(pair[1], side=1)
                entry["traces"] = [t0, t1]
                entry["decomp"] = decompose_pair_trajectory(t0, t1)
                entry["far_layers"] = list(locations(pair[0])["far"])
            rows_out.append(entry)
    return rows_out
