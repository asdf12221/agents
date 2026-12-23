"""Unified train/eval runner for Round-2 mechanism-native methods (action_methods_v2)."""

from time import perf_counter
import torch

from action_control.intervene import finish, natural
from action_methods.common import late_layers, make_neutral_tail, suffix_layers
from action_methods.runner import summarize_methods, write_report
from pollution_intervene import hook

from . import ALL_V2_METHODS, TRAINED_V2
from .learned_v2 import (
    LearnedALiBiInverse,
    NeuralFeedbackController,
    RoPESTN,
    rope_stn_features,
    run_v2_alibi_inv,
    run_v2_neural_ctrl,
    run_v2_rope_stn,
)
from .zero_train_v2 import (
    continuous_rephase_late,
    run_v2_eq_rope,
    run_v2_m7_fixed,
    run_v2_mid_cfg,
    run_v2_mirror_rope,
    run_v2_mlp_gain,
    run_v2_skip_anchor,
    secant_root,
    suffix_attn_balance,
)

ALPHA_SWEEP_GRID = (0.25, 0.50, 0.75, 1.00)


def arm_names_v2(selected_methods: list, alpha_sweep: bool = False) -> list:
    """Return ordered list of evaluated arms including base, ablations, and optional alpha sweep."""
    arms = ["base"]
    for m in selected_methods:
        if m == "V2_mlp_gain":
            arms.extend(["V2_mlp_gain", "V2_skip_anchor"])
        elif m == "V2_m7_fixed":
            arms.extend(["V2_m7_fixed", "V2_m7_fixed_15"])
        else:
            arms.append(m)
    if alpha_sweep:
        for a in ALPHA_SWEEP_GRID:
            arms.append(f"V2_alpha_{int(round(a * 100)):03d}")
    return arms


def candidate_axis(ctx, task: dict):
    """Return unembedding difference vector w_gold - w_rival on CPU float32."""
    gold_ids = ctx.tok.encode(str(task["gold"]["arguments"]["code"]), add_special_tokens=False)
    rival_ids = ctx.tok.encode(str(task["foil"]), add_special_tokens=False)
    w = ctx.model.lm_head.weight.detach()
    for g, r in zip(gold_ids, rival_ids):
        if g != r:
            return (w[g].float() - w[r].float()).cpu()
    if gold_ids and rival_ids and gold_ids[0] != rival_ids[0]:
        return (w[gold_ids[0]].float() - w[rival_ids[0]].float()).cpu()
    return None


def collect_train_features_v2(ctx, sample, selected_methods: list):
    """Collect train-family supervision for V2_rope_stn, V2_neural_ctrl, and V2_alibi_inv."""
    meta, ids, events, tasks = sample
    cut = meta["cut"]
    ctx.start(ids[0], cut)
    tails = [x[cut:] for x in ids]
    n_layers = len(ctx.blocks)
    s_layers = list(suffix_layers(n_layers))
    l_layers = late_layers(ctx)

    bag = dict(stn=[], ctrl=[], alibi=[])

    # 1. V2_rope_stn: self-supervised equilibrium alpha* via secant root-finding under q_null
    if "V2_rope_stn" in selected_methods:
        n_tail = make_neutral_tail(ctx.tok, tails[0], tails[1])
        alpha_star, _ = secant_root(
            lambda a: suffix_attn_balance(ctx, n_tail, events, s_layers, a),
            a0=0.0,
            a1=0.5,
            steps=2,
        )
        cap_layer = max(0, s_layers[0] - 1)
        for tail in tails:
            holder = {}

            def _cap(mod, args, out):
                h = out[0] if isinstance(out, tuple) else out
                holder["h"] = h[0, -1].detach().float().cpu()

            with hook(ctx.blocks[cap_layer], _cap):
                ctx.forward(tail)
            feat = rope_stn_features(min(events[0]), min(events[1]), ctx.cut, holder["h"])
            bag["stn"].append(dict(feat=feat, alpha_target=float(alpha_star)))

    # 2. V2_alibi_inv: neutral-query log attention ratio -log(a_E / a_L) at alpha=0
    if "V2_alibi_inv" in selected_methods:
        n_tail = make_neutral_tail(ctx.tok, tails[0], tails[1])
        log_ratio = suffix_attn_balance(ctx, n_tail, events, s_layers, alpha=0.0)
        geom = LearnedALiBiInverse.pair_features(min(events[0]), min(events[1]), ctx.cut)
        bag["alibi"].append(dict(geom=geom, bias_target=float(-log_ratio)))

    # 3. V2_neural_ctrl: late-layer candidate-axis trajectories (L_pivot+1 .. N-1)
    if "V2_neural_ctrl" in selected_methods:
        base, pair = zip(*(natural(ctx, t, events, task) for t, task in zip(tails, tasks)))
        for side, (st, task) in enumerate(zip(pair, tasks)):
            if st is None:
                continue
            axis = candidate_axis(ctx, task)
            if axis is None:
                continue
            # Build per-layer summary + projections along (w_gold - w_rival)
            summaries, a_proj, m_proj = [], [], []
            h_cur = st.pivot.detach().float().cpu()
            init_margin = float(h_cur @ axis)
            ok = True
            for j in l_layers:
                if j not in st.attn or j not in st.mlp:
                    ok = False
                    break
                da = st.attn[j][0, -1].detach().float().cpu()
                dm = st.mlp[j][0, -1].detach().float().cpu()
                lnorm = j / max(1, n_layers - 1)
                summaries.append(NeuralFeedbackController._layer_summary(h_cur, da, dm, lnorm))
                a_proj.append(float(da @ axis))
                m_proj.append(float(dm @ axis))
                h_cur = h_cur + da + dm
            if ok and summaries:
                bag["ctrl"].append(
                    dict(
                        summaries=torch.stack(summaries),
                        attn_proj=torch.tensor(a_proj, dtype=torch.float32),
                        mlp_proj=torch.tensor(m_proj, dtype=torch.float32),
                        init_margin=init_margin,
                    )
                )
    return bag


def fit_all_models_v2(train_bags: list, selected_methods: list, seed: int, epochs: int):
    """Fit requested Round-2 trained methods from collected train bags."""
    states, info = {}, {}
    stn_rows = [r for b in train_bags for r in b.get("stn", [])]
    ctrl_rows = [r for b in train_bags for r in b.get("ctrl", [])]
    alibi_rows = [r for b in train_bags for r in b.get("alibi", [])]

    if "V2_rope_stn" in selected_methods:
        st, meta = RoPESTN.fit(stn_rows, seed=seed, epochs=epochs)
        info["V2_rope_stn"] = meta
        if st is not None:
            states["V2_rope_stn"] = st

    if "V2_neural_ctrl" in selected_methods:
        st, meta = NeuralFeedbackController.fit(ctrl_rows, seed=seed + 10, epochs=epochs)
        info["V2_neural_ctrl"] = meta
        if st is not None:
            states["V2_neural_ctrl"] = st

    if "V2_alibi_inv" in selected_methods:
        st, meta = LearnedALiBiInverse.fit(alibi_rows, seed=seed + 20, epochs=epochs)
        info["V2_alibi_inv"] = meta
        if st is not None:
            states["V2_alibi_inv"] = st

    return states, info


def load_models_v2(states: dict) -> dict:
    models = {}
    if "V2_rope_stn" in states:
        models["V2_rope_stn"] = RoPESTN(states["V2_rope_stn"])
    if "V2_neural_ctrl" in states:
        models["V2_neural_ctrl"] = NeuralFeedbackController(states["V2_neural_ctrl"])
    if "V2_alibi_inv" in states:
        models["V2_alibi_inv"] = LearnedALiBiInverse(states["V2_alibi_inv"])
    return models


def evaluate_one_v2(
    ctx,
    sample,
    selected_methods: list,
    models: dict,
    alpha_sweep: bool = False,
):
    """Run baseline and all selected Round-2 methods on one paired example."""
    meta, ids, events, tasks = sample
    if ctx is not None:
        missing = (set(selected_methods) & set(TRAINED_V2)) - models.keys()
        if missing:
            raise ValueError(f"Unfitted V2 methods: {sorted(missing)}")
    row = dict(meta=meta)
    if ctx is None:
        return row

    if ctx.device.type == "cuda":
        torch.cuda.synchronize(ctx.device)
    started = perf_counter()

    cut = meta["cut"]
    ctx.start(ids[0], cut)
    tails = [x[cut:] for x in ids]
    base, pair = zip(*(natural(ctx, t, events, task) for t, task in zip(tails, tasks)))
    eligible = bool(all(pair) and pair[0].pre == pair[1].pre)

    arms = {"base": list(base)}
    diagnostics = {}

    # 1. V2_eq_rope: Zero-Bias Equilibrium RoPE Solver
    if "V2_eq_rope" in selected_methods:
        res, diag = [], []
        for side, (tail, task) in enumerate(zip(tails, tasks)):
            r, d = run_v2_eq_rope(ctx, tail, tails[1 - side], events, task, steps=2)
            res.append(r)
            diag.append(d)
        arms["V2_eq_rope"] = res
        diagnostics["V2_eq_rope"] = diag

    # 2. V2_mirror_rope: Mirror RoPE Marginalized Decoding
    if "V2_mirror_rope" in selected_methods:
        res, diag = [], []
        for side, (tail, task, st) in enumerate(zip(tails, tasks, pair)):
            if st is None:
                res.append(base[side])
                diag.append(None)
                continue
            r, d = run_v2_mirror_rope(ctx, tail, st.pre, events, task)
            res.append(r)
            diag.append(d)
        arms["V2_mirror_rope"] = res
        diagnostics["V2_mirror_rope"] = diag

    # 3. V2_mid_cfg: Mid-Layer Suffix CFG
    if "V2_mid_cfg" in selected_methods:
        res, diag = [], []
        for side, (tail, task) in enumerate(zip(tails, tasks)):
            r, d = run_v2_mid_cfg(ctx, tail, tails[1 - side], events, task, gamma=2.0)
            res.append(r)
            diag.append(d)
        arms["V2_mid_cfg"] = res
        diagnostics["V2_mid_cfg"] = diag

    # 4. V2_mlp_gain + V2_skip_anchor: Late-MLP Loop-Gain Damping & Pivot Skip-Anchor
    if "V2_mlp_gain" in selected_methods:
        r_mlp, r_skip, d_mlp = [], [], []
        for side, (tail, task, st) in enumerate(zip(tails, tasks, pair)):
            if st is None:
                r_mlp.append(base[side])
                r_skip.append(base[side])
                d_mlp.append(None)
                continue
            rm, dm = run_v2_mlp_gain(ctx, tail, st.pre, task, eta=0.5)
            rs, _ = run_v2_skip_anchor(ctx, tail, st.pre, task, alpha=0.35)
            r_mlp.append(rm)
            r_skip.append(rs)
            d_mlp.append(dm)
        arms["V2_mlp_gain"] = r_mlp
        arms["V2_skip_anchor"] = r_skip
        diagnostics["V2_mlp_gain"] = d_mlp

    # 5. V2_m7_fixed: Fixed-lambda Neutral Debiasing (lam=1.0 and lam=1.5)
    if "V2_m7_fixed" in selected_methods:
        r10, r15, d10 = [], [], []
        for side, (tail, task, st) in enumerate(zip(tails, tasks, pair)):
            if st is None:
                r10.append(base[side])
                r15.append(base[side])
                d10.append(None)
                continue
            rival_tail = tails[1 - side]
            a10, diag10 = run_v2_m7_fixed(ctx, tail, rival_tail, st.pre, task, lam=1.0, temp_diag=3.0)
            a15, _ = run_v2_m7_fixed(ctx, tail, rival_tail, st.pre, task, lam=1.5, temp_diag=3.0)
            r10.append(a10)
            r15.append(a15)
            d10.append(diag10)
        arms["V2_m7_fixed"] = r10
        arms["V2_m7_fixed_15"] = r15
        diagnostics["V2_m7_fixed"] = d10

    # 6. V2_rope_stn: Differentiable RoPE-STN
    if "V2_rope_stn" in selected_methods:
        res, diag = [], []
        for tail, task in zip(tails, tasks):
            r, d = run_v2_rope_stn(ctx, tail, events, task, models["V2_rope_stn"])
            res.append(r)
            diag.append(d)
        arms["V2_rope_stn"] = res
        diagnostics["V2_rope_stn"] = diag

    # 7. V2_neural_ctrl: Shared-Weight Neural Layer-Wise Feedback Controller
    if "V2_neural_ctrl" in selected_methods:
        res, diag = [], []
        for side, (tail, task, st) in enumerate(zip(tails, tasks, pair)):
            if st is None:
                res.append(base[side])
                diag.append(None)
                continue
            r, d = run_v2_neural_ctrl(ctx, tail, st.pre, task, models["V2_neural_ctrl"])
            res.append(r)
            diag.append(d)
        arms["V2_neural_ctrl"] = res
        diagnostics["V2_neural_ctrl"] = diag

    # 8. V2_alibi_inv: Learned ALiBi-Inverse Attention Bias Kernel
    if "V2_alibi_inv" in selected_methods:
        res, diag = [], []
        for tail, task in zip(tails, tasks):
            r, d = run_v2_alibi_inv(ctx, tail, events, task, models["V2_alibi_inv"])
            res.append(r)
            diag.append(d)
        arms["V2_alibi_inv"] = res
        diagnostics["V2_alibi_inv"] = diag

    # Optional continuous alpha sweep for Study 1 (Wide vs Back equilibrium phase curve)
    if alpha_sweep:
        s_layers = list(suffix_layers(len(ctx.blocks)))
        for a in ALPHA_SWEEP_GRID:
            res = []
            for tail, task in zip(tails, tasks):
                with continuous_rephase_late(ctx, events, s_layers, alpha=a, symmetric=True):
                    y = ctx.forward(tail).logits[0, -1]
                res.append(finish(ctx, [], y, task))
            arms[f"V2_alpha_{int(round(a * 100)):03d}"] = res

    if ctx.device.type == "cuda":
        torch.cuda.synchronize(ctx.device)

    row.update(
        eligible=eligible,
        boundaries=[len(x.pre) if x else None for x in pair],
        arms=arms,
        diagnostics=diagnostics,
        seconds=perf_counter() - started,
    )
    return row
