"""Late-layer response measurements. See README for competing predictions.

Crossing alone cannot separate opposition to the current leader from a return
toward the original state. Report first-layer writes at partial attenuation,
neutralization and reversal together with directional intervention controls.
"""

from __future__ import annotations

from contextlib import ExitStack
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from discovery_carry import kv
from pollution_intervene import hook
from recovery.intervene import eligible, locations, observe, random_like, replay_check
from retention.edit import delta
from retention.observe import complete, score
from .trajectory import observable, classify_pair_outcome, logit_axis_late_minus_early


def _capture_head_writes(obs, side: int, far_layers: Sequence[int]) -> dict:
    """Exact per-head logit-axis writes in far_layers via o_proj pre-hook."""
    obs.position()
    ctx = obs.ctx
    norm = ctx.model.model.norm
    axis_unscaled, eps = logit_axis_late_minus_early(obs, side)

    n_heads = int(ctx.model.config.num_attention_heads)
    head_inputs: Dict[int, torch.Tensor] = {}
    pre_states: Dict[int, torch.Tensor] = {}
    raw_end: Dict[str, torch.Tensor] = {}

    with ExitStack() as stack:

        def grab_end(mod, args):
            raw_end["h"] = args[0][0, -1].float().clone()

        stack.callback(norm.register_forward_pre_hook(grab_end).remove)

        for j in far_layers:
            block = ctx.blocks[j]

            def save_pre(mod, args, j=j):
                pre_states[j] = args[0][0, -1].float().clone()

            def save_oproj_in(mod, args, j=j):
                head_inputs[j] = args[0][0, -1].float().clone()

            stack.callback(block.register_forward_pre_hook(save_pre).remove)
            stack.callback(block.self_attn.o_proj.register_forward_pre_hook(save_oproj_in).remove)

        y = obs.step(output_attentions=True).logits[0, -1]

    replay_check(obs, score(ctx, y, obs.pair))
    ref_scale = float((raw_end["h"].square().mean() + eps).rsqrt())
    axis = axis_unscaled * ref_scale

    head_writes: Dict[str, List[float]] = {}
    layer_d_pre: Dict[str, float] = {}
    max_recon_err = 0.0

    for j in far_layers:
        o_proj = ctx.blocks[j].self_attn.o_proj
        w_o = o_proj.weight.detach().float()
        z = head_inputs[j]
        head_dim = z.numel() // n_heads
        u_head = (w_o.T @ axis).view(n_heads, head_dim)
        z_head = z.view(n_heads, head_dim)
        per_head = (z_head * u_head).sum(dim=-1)
        head_writes[str(j)] = per_head.tolist()
        layer_d_pre[str(j)] = float(pre_states[j] @ axis)

        full_out = F.linear(z.to(o_proj.weight.dtype), o_proj.weight.detach(), o_proj.bias.detach() if o_proj.bias is not None else None).float()
        bias_proj = float(o_proj.bias.float() @ axis) if o_proj.bias is not None else 0.0
        recon_err = abs(float(per_head.sum()) + bias_proj - float(full_out @ axis))
        if recon_err > max_recon_err:
            max_recon_err = recon_err

    return {
        "ref_scale": ref_scale,
        "head_writes": head_writes,
        "layer_d_pre": layer_d_pre,
        "max_recon_err": float(max_recon_err),
    }


def run_mid_intervention(
    obs,
    side: int,
    *,
    mid_delta: Optional[torch.Tensor] = None,
    lock: str = "",
    zero_attn: bool = False,
    kv_odds_shift: Optional[float] = None,
    ablate_heads: Optional[Dict[int, Sequence[int]]] = None,
    reference_scale: Optional[float] = None,
    probe_dir: Optional[torch.Tensor] = None,
    complete_suffix: bool = False,
    features: bool = False,
) -> dict:
    """Single-token causal intervention at loc['far'][0] with exact downstream accounting.

    - mid_delta: residual vector added to block[far[0]] input at the digit position.
    - lock: subset of 'A', 'M' to clamp far-layer Attn / MLP to untreated obs.attn / obs.mlp.
    - zero_attn: zero out far-layer Attn write (for Attn->MLP coupling ratio).
    - kv_odds_shift: if set (e.g. +3.0 shifts far-layer KV attention toward early event 0,
      -3.0 shifts away from early event 0 toward late event 1), tests H2 KV re-reading.
    - ablate_heads: {layer_idx: [head_idx, ...]} zeroed inside self_attn.o_proj pre-hook.
    - probe_dir: optional unit vector (e.g., orthogonal direction u_perp) to measure
      projection of far-layer Attn/MLP writes along that direction (tests H3).
    """
    obs.position()
    ctx = obs.ctx
    loc = locations(obs)
    far = loc["far"]
    axis_unscaled, eps = logit_axis_late_minus_early(obs, side)
    n_heads = int(ctx.model.config.num_attention_heads)

    states: Dict[str, torch.Tensor] = {}
    event_reads = {}
    pre = {}
    writes_a: Dict[int, torch.Tensor] = {}
    writes_m: Dict[int, torch.Tensor] = {}

    with ExitStack() as stack:
        if mid_delta is not None:

            def inject_mid(mod, args):
                x = args[0]
                if x.shape[:2] != (1, 1):
                    raise ValueError("Expected single-token digit step")
                new = (x.float() + mid_delta.view_as(x).float()).to(x.dtype)
                states["mid_after"] = new[0, -1].float().clone()
                return (new, *args[1:])

            stack.callback(ctx.blocks[far[0]].register_forward_pre_hook(inject_mid).remove)
        else:

            def grab_mid(mod, args):
                states["mid_after"] = args[0][0, -1].float().clone()

            stack.callback(ctx.blocks[far[0]].register_forward_pre_hook(grab_mid).remove)

        def grab_final(mod, args):
            states["final"] = args[0][0, -1].float().clone()

        stack.callback(ctx.model.model.norm.register_forward_pre_hook(grab_final).remove)

        for j in far:
            block = ctx.blocks[j]

            if features:
                def capture_input(mod, args, j=j):
                    pre[j] = args[0][0, -1].float().clone()
                stack.callback(block.register_forward_pre_hook(capture_input).remove)
            if ablate_heads and j in ablate_heads:
                head_ids = list(ablate_heads[j])

                def mask_heads(mod, args, head_ids=head_ids):
                    z = args[0].clone()
                    head_dim = z.shape[-1] // n_heads
                    zv = z.view(z.shape[0], z.shape[1], n_heads, head_dim)
                    for h in head_ids:
                        zv[:, :, h, :] = 0
                    return (zv.reshape_as(z), *args[1:])

                stack.callback(block.self_attn.o_proj.register_forward_pre_hook(mask_heads).remove)

            def rec_a(mod, args, out, j=j):
                x = out[0]
                if out[1] is None:
                    raise ValueError("Event attribution requires eager attention")
                if lock == "" and not zero_attn and kv_odds_shift is None and not ablate_heads:
                    # Separate reallocation of attention from the signed value write.
                    w = out[1][:,:,-1,:].float()
                    v = kv(ctx.cache,j)[1]
                    head_axis = (mod.o_proj.weight.detach().T @ axis_unscaled.to(mod.o_proj.weight)).float()
                    head_axis = head_axis.reshape(n_heads,-1)
                    rows = []
                    for span in obs.events[0]:
                        coeff = w[:,:,span]
                        values = v[:,:,span,:].float().repeat_interleave(n_heads//v.shape[1],dim=1)
                        per_head = ((coeff.unsqueeze(-1)*values).sum(2)[0]*head_axis).sum(-1)
                        rows.append([float(coeff.sum(-1).mean()),float(per_head.sum())])
                    event_reads[j] = rows
                if "A" in lock:
                    x = obs.attn[j]
                elif zero_attn:
                    x = torch.zeros_like(x)
                elif kv_odds_shift is not None and out[1] is not None:
                    d_vec = torch.full(
                        (1, n_heads, 1, 1),
                        float(kv_odds_shift),
                        device=out[1].device,
                        dtype=torch.float32,
                    )
                    dx = delta(mod, out[1], kv(ctx.cache, j)[1], obs.events[0], d_vec)
                    x = (x.float() + dx.float()).to(x.dtype)
                writes_a[j] = x[0, -1].float().clone()
                return (x, *out[1:])

            def rec_m(mod, args, out, j=j):
                x = out
                if "M" in lock:
                    x = obs.mlp[j]
                writes_m[j] = x[0, -1].float().clone()
                return x

            stack.enter_context(hook(block.self_attn, rec_a))
            stack.enter_context(hook(block.mlp, rec_m))

        y = obs.step(output_attentions=True).logits[0, -1]

    r = score(ctx, y, obs.pair)
    r["first"] = r["choice"]
    if complete_suffix:
        r["full_choice"] = complete(ctx, obs.task, obs.pre, y)["choice"]

    if reference_scale is None:
        reference_scale = float((states["final"].square().mean() + eps).rsqrt())
    axis = axis_unscaled * reference_scale

    sum_a = sum(writes_a[j] for j in far)
    sum_m = sum(writes_m[j] for j in far)
    out_dict = {
        "choice": r["choice"],
        "margin": float(r["margin"]),
        "ref_scale": float(reference_scale),
        "D_mid": float(states["mid_after"] @ axis),
        "dD_far_a": float(sum_a @ axis),
        "dD_far_m": float(sum_m @ axis),
        "D_final": float(states["final"] @ axis),
        "a_norm": float(sum_a.norm()),
        "m_norm": float(sum_m.norm()),
    }
    out_dict["event_mass_and_write"] = {
        str(j): [[mass, write*reference_scale] for mass,write in rows]
        for j,rows in event_reads.items()
    }
    if complete_suffix:
        out_dict["full_choice"] = r["full_choice"]
    out_dict["first_attn"] = float(writes_a[far[0]] @ axis)
    out_dict["layer_writes"] = [[float(writes_a[j] @ axis), float(writes_m[j] @ axis)] for j in far]
    if features:
        own_scale = float((states["final"].square().mean() + eps).rsqrt())
        out_dict["obs_features"] = observable(ctx, y, own_scale, pre, writes_a, writes_m, far)
    if probe_dir is not None:
        u_p = probe_dir.float() / probe_dir.float().norm().clamp_min(1e-12)
        out_dict["probe_mid"] = float(states["mid_after"] @ u_p)
        out_dict["probe_far_a"] = float(sum_a @ u_p)
        out_dict["probe_far_m"] = float(sum_m @ u_p)
    return out_dict


def run_hypothesis_suite_on_obs(obs, side: int, min_push_mag: float = 2.0, *, decode=False) -> dict:
    """Execute the unified H1/H2/H3/H4 + Attn->MLP coupling discriminator on one obs."""
    obs.position()
    ctx = obs.ctx
    far = locations(obs)["far"]
    axis_unscaled, eps = logit_axis_late_minus_early(obs, side)

    base = run_mid_intervention(obs, side, features=True)
    ref_scale = base["ref_scale"]
    axis = axis_unscaled * ref_scale
    u_norm_sq = float(axis @ axis)
    u_unit = axis / max(math.sqrt(u_norm_sq), 1e-12)

    d_orig = base["D_mid"]
    sign_orig = 1.0 if d_orig >= 0.0 else -1.0
    mag_D = max(abs(d_orig), min_push_mag)

    def vec_for_dD(delta_D: float) -> torch.Tensor:
        return (delta_D / max(u_norm_sq, 1e-12)) * axis

    v_same = vec_for_dD(sign_orig * mag_D)
    v_half = vec_for_dD(-0.5 * d_orig)
    v_zero = vec_for_dD(-d_orig)
    v_cross = vec_for_dD(-d_orig - sign_orig * mag_D)

    target_norm = float(v_same.norm())
    seed_base = (obs.r["semantic"], side, "hyp")
    raw_orth = random_like(v_same, (*seed_base, "orth")).float()
    raw_orth = raw_orth - (raw_orth @ u_unit) * u_unit
    u_orth = raw_orth / raw_orth.norm().clamp_min(1e-12)
    v_orth = u_orth * target_norm

    v_rand = random_like(v_same, (*seed_base, "rand")).float()
    v_rand = v_rand * (target_norm / v_rand.norm().clamp_min(1e-12))

    # H2 KV direction:
    # obs.events[0] = (early_span, late_span).
    # Positive kv_odds_shift boosts early event 0; negative suppresses early event 0 (boosts late event 1).
    # If sign_orig > 0 (leader = late B, non-leader = early A):
    #   suppress_nonleader -> suppress early A -> kv_odds_shift = -3.0
    #   suppress_leader    -> suppress late B  -> kv_odds_shift = +3.0
    shift_suppress_nonleader = -3.0 * sign_orig
    shift_suppress_leader = +3.0 * sign_orig

    arms = {
        "base": base,
        "push_same": run_mid_intervention(obs, side, features=True, mid_delta=v_same, reference_scale=ref_scale, probe_dir=u_unit),
        "push_half": run_mid_intervention(obs, side, mid_delta=v_half, reference_scale=ref_scale, probe_dir=u_unit),
        "zero_D": run_mid_intervention(obs, side, features=True, mid_delta=v_zero, reference_scale=ref_scale, probe_dir=u_unit),
        "push_cross": run_mid_intervention(obs, side, features=True, mid_delta=v_cross, reference_scale=ref_scale, probe_dir=u_unit),
        "push_orth": run_mid_intervention(obs, side, mid_delta=v_orth, reference_scale=ref_scale, probe_dir=u_orth),
        "base_orth_probe": run_mid_intervention(obs, side, reference_scale=ref_scale, probe_dir=u_orth),
        "push_rand": run_mid_intervention(obs, side, mid_delta=v_rand, reference_scale=ref_scale, probe_dir=u_unit),
        "kv_suppress_nonleader": run_mid_intervention(obs, side, kv_odds_shift=shift_suppress_nonleader, reference_scale=ref_scale),
        "kv_suppress_leader": run_mid_intervention(obs, side, kv_odds_shift=shift_suppress_leader, reference_scale=ref_scale),
        "base_lockA": run_mid_intervention(obs, side, lock="A", reference_scale=ref_scale),
        "base_zeroA": run_mid_intervention(obs, side, zero_attn=True, reference_scale=ref_scale),
        "push_cross_lockA": run_mid_intervention(obs, side, mid_delta=v_cross, lock="A", reference_scale=ref_scale),
        "push_cross_lockM": run_mid_intervention(obs, side, mid_delta=v_cross, lock="M", reference_scale=ref_scale),
        "push_same_lockA": run_mid_intervention(obs, side, features=True, mid_delta=v_same, lock="A", reference_scale=ref_scale),
        "push_same_lockM": run_mid_intervention(obs, side, features=True, mid_delta=v_same, lock="M", reference_scale=ref_scale),
    }

    # Diagnostic summary per obs
    # Symmetric interventions on the same prompt. Correctness only defines the
    # experimental direction, never an input to the detector.
    for name, direction in (("toward_gold", 2*side-1), ("toward_foil", 1-2*side)):
        for lock in ("", "A", "M"):
            arms[name + lock] = run_mid_intervention(
                obs, side, mid_delta=vec_for_dD(direction * mag_D), lock=lock,
                reference_scale=ref_scale, complete_suffix=decode)
    # A fixed dose on both questions makes common vs opposite changes comparable.
    for name, direction in (("fixed_early",-1),("fixed_late",1)):
        arms[name] = run_mid_intervention(obs,side,mid_delta=vec_for_dD(direction*min_push_mag),
                                          reference_scale=ref_scale)
    h1_vs_h4_zero_pull = arms["zero_D"]["dD_far_a"] * sign_orig
    base_opp = (arms["base"]["dD_far_a"] * sign_orig) < 0
    cross_flip = (base_opp and d_orig * arms["push_cross"]["D_mid"] < 0
                  and arms["push_cross"]["dD_far_a"] * sign_orig > 0)

    base_damp = -arms["base"]["dD_far_a"] * sign_orig
    kv_nonleader_damp = -arms["kv_suppress_nonleader"]["dD_far_a"] * sign_orig
    kv_leader_damp = -arms["kv_suppress_leader"]["dD_far_a"] * sign_orig

    damp_u = -sign_orig * (arms["push_same"]["probe_far_a"] - (arms["base"]["dD_far_a"] / max(math.sqrt(u_norm_sq), 1e-12))) / max(target_norm, 1e-12)
    damp_orth = -(arms["push_orth"]["probe_far_a"] - arms["base_orth_probe"]["probe_far_a"]) / max(target_norm, 1e-12)

    delta_m_when_zeroA = arms["base_zeroA"]["dD_far_m"] - arms["base"]["dD_far_m"]
    removed_a = -arms["base"]["dD_far_a"]
    mlp_comp_ratio = float(-delta_m_when_zeroA / removed_a) if abs(removed_a) > 0.1 else None

    head_info = _capture_head_writes(obs, side, far)

    return {
        "side": side,
        "D_orig": float(d_orig),
        "sign_orig": float(sign_orig),
        "push_norm": float(target_norm),
        "arms": arms,
        "diagnostics": {
            "base_attn_opposes_orig": bool(base_opp),
            "cross_attn_flips_sign": bool(cross_flip),
            "zero_D_pull_toward_orig": float(h1_vs_h4_zero_pull),
            "base_anti_leader_damp": float(base_damp),
            "kv_suppress_nonleader_damp": float(kv_nonleader_damp),
            "kv_suppress_leader_damp": float(kv_leader_damp),
            "damp_frac_axis": float(damp_u),
            "damp_frac_orth": float(damp_orth),
            "axis_to_orth_damp_ratio": float(damp_u / max(abs(damp_orth), 1e-4)),
            "mlp_comp_ratio_on_zeroA": mlp_comp_ratio,
        },
        "head_anatomy": head_info,
    }


def rank_suppression_heads(records: Sequence[dict], top_k: int = 8) -> dict:
    """Identify Top-K anti-leader (copy-suppression) heads across all far layers."""
    buckets: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    for rec in records:
        if not rec.get("eligible") or "hypotheses" not in rec:
            continue
        for side_rec in rec["hypotheses"]:
            ha = side_rec["head_anatomy"]
            for l_str, writes in ha["head_writes"].items():
                l_idx = int(l_str)
                d_pre = float(ha["layer_d_pre"][l_str])
                for h_idx, w in enumerate(writes):
                    buckets.setdefault((l_idx, h_idx), []).append((d_pre, float(w)))

    ranked = []
    for (l_idx, h_idx), pairs in buckets.items():
        arr = np.asarray(pairs, dtype=np.float64)
        d_vals, w_vals = arr[:, 0], arr[:, 1]
        active = np.abs(d_vals) > 0.5
        if not np.any(active):
            continue
        anti_score = float(np.mean(-w_vals[active] * np.sign(d_vals[active])))
        opp_rate = float(np.mean((w_vals[active] * d_vals[active]) < 0))
        if float(np.std(d_vals)) > 1e-8 and float(np.std(w_vals)) > 1e-8:
            corr = float(np.corrcoef(d_vals, w_vals)[0, 1])
        else:
            corr = 0.0
        ranked.append(
            {
                "layer": l_idx,
                "head": h_idx,
                "anti_leader_score": anti_score,
                "opp_sign_rate": opp_rate,
                "corr_w_D": corr,
                "mean_abs_write": float(np.mean(np.abs(w_vals))),
            }
        )

    ranked.sort(key=lambda x: x["anti_leader_score"], reverse=True)
    top = ranked[:top_k]
    top_map: Dict[int, List[int]] = {}
    for item in top:
        top_map.setdefault(item["layer"], []).append(item["head"])
    return {
        "top_k": top_k,
        "top_heads": top,
        "top_head_map": {str(k): v for k, v in top_map.items()},
        "total_heads_scored": len(ranked),
    }


def evaluate_head_ablation_control(
    ctx,
    prepared_list: Sequence,
    p: int,
    top_head_map: Dict[int, List[int]],
    layout: str = "back",
    max_pairs: int = 32,
) -> dict:
    """Causal verification: ablate Top-K anti-leader heads vs count-matched random heads."""
    from controlprobe.design import CELLS

    if ctx is None or not top_head_map:
        return {"n_pairs": 0}

    n_heads = int(ctx.model.config.num_attention_heads)
    rng = np.random.default_rng(2051199)
    rand_head_map: Dict[int, List[int]] = {}
    for l_idx, heads in top_head_map.items():
        pool = [h for h in range(n_heads) if h not in heads]
        if len(pool) < len(heads):
            return {"n_pairs": 0, "status": "insufficient_random_heads"}
        k = len(heads)
        rand_head_map[l_idx] = rng.choice(pool, size=k, replace=False).tolist() if k > 0 else []

    cases = []
    base_damp, top_damp, rand_damp = [], [], []
    base_bc, top_bc, rand_bc = 0, 0, 0
    n_pairs = 0

    for cell in CELLS:
        for prepared in prepared_list:
            cut, data = prepared[0], prepared[1]
            if n_pairs >= max_pairs:
                break
            ab = data[(layout, *cell)]
            ctx.start(ab[0][1], cut)
            pair = observe(ctx, ab, p)
            if not eligible(pair):
                continue
            n_pairs += 1
            c_base, c_top, c_rand = [], [], []
            for side, obs in enumerate(pair):
                r_b = run_mid_intervention(obs, side)
                r_t = run_mid_intervention(obs, side, ablate_heads=top_head_map, reference_scale=r_b["ref_scale"])
                r_r = run_mid_intervention(obs, side, ablate_heads=rand_head_map, reference_scale=r_b["ref_scale"])
                s = 1.0 if r_b["D_mid"] >= 0 else -1.0
                base_damp.append(-r_b["dD_far_a"] * s)
                top_damp.append(-r_t["dD_far_a"] * s)
                rand_damp.append(-r_r["dD_far_a"] * s)
                c_base.append(r_b["choice"])
                c_top.append(r_t["choice"])
                c_rand.append(r_r["choice"])
            cases.append(dict(family=ab[0][0]["family"], cell=cell, base=c_base, top=c_top, random=c_rand))
            base_bc += int(c_base == ["correct", "correct"])
            top_bc += int(c_top == ["correct", "correct"])
            rand_bc += int(c_rand == ["correct", "correct"])

    return {
        "cases": cases, "n_pairs": n_pairs,
        "layout": layout,
        "top_head_map": {str(k): v for k, v in top_head_map.items()},
        "rand_head_map": {str(k): v for k, v in rand_head_map.items()},
        "mean_anti_leader_damp_base": float(np.mean(base_damp)) if base_damp else 0.0,
        "mean_anti_leader_damp_ablate_top": float(np.mean(top_damp)) if top_damp else 0.0,
        "mean_anti_leader_damp_ablate_rand": float(np.mean(rand_damp)) if rand_damp else 0.0,
        "both_correct_base": base_bc,
        "both_correct_ablate_top": top_bc,
        "both_correct_ablate_rand": rand_bc,
    }


def evaluate_hypotheses_batch(ctx, prepared, p: int, layouts: Sequence[str] = ("wide", "back")) -> List[dict]:
    """Run Study 2 hypothesis discrimination on all cells in one seed."""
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
                entry["hypotheses"] = [
                    run_hypothesis_suite_on_obs(pair[0], side=0, decode=True),
                    run_hypothesis_suite_on_obs(pair[1], side=1, decode=True),
                ]
            rows_out.append(entry)
    return rows_out
