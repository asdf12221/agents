"""Unified train/eval runner and paired + cross-order reporting for action_methods."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from action_control.intervene import correct, natural, prompt
from action_control.phase import js as phase_js, select as phase_select
from action_control.report import both_late, paired, wins
from action_control.tasks import STAGES, VIEWS, cells, examples
from binding_screen import prefix
from design import dump

from . import ALL_METHODS, TRAINED_METHODS
from .common import antagonism_stats, late_layers
from .flow_models import (
    AntagonisticResidualFlow,
    CounterfactualBridgeFlow,
    FlowGatedSuffixRoPE,
    collect_bridge_aug_rows,
    joint_risk_feature,
    run_m1_antagonistic_flow,
    run_m2_flow_gated_rope,
    run_m3b_bridge_flow,
)
from .zero_train import (
    run_m3_parallel_rope,
    run_m6_mlp_damping,
    run_m7_neutral_debias,
)


def arm_names(selected_methods: list) -> list:
    """Return ordered list of evaluated arms including base and ablations."""
    arms = ["base"]
    for m in selected_methods:
        if m == "M3_parallel_rope":
            arms.extend(["M3_parallel_rope", "M3_parallel_rope_nomask"])
        elif m == "M6_mlp_damping":
            arms.extend(["M6_mlp_damping", "M6_mlp_damping_full"])
        elif m == "M7_neutral_debias":
            arms.extend(["M7_neutral_debias", "M7_neutral_debias_logits"])
        else:
            arms.append(m)
    return arms


def collect_train_features_one(ctx, sample, selected_methods: list, step: int, eps: int):
    """Collect train-only normal/unbiased trajectories for M1, M2, and M3b."""
    meta, ids, events, tasks = sample
    cut = meta["cut"]
    ctx.start(ids[0], cut)
    tails = [x[cut:] for x in ids]
    base, pair = zip(*(natural(ctx, t, events, task) for t, task in zip(tails, tasks)))
    eligible = bool(all(pair) and pair[0].pre == pair[1].pre)

    bag = dict(m1=[], m2=[], m3b=[])
    if not eligible:
        return bag

    # Only learn from baseline-correct trajectories (One-Class / layout-invariant targets).
    n_layers = len(ctx.blocks)
    layers = late_layers(ctx)
    if "M1_antagonistic_flow" in selected_methods:
        for side, st in enumerate(pair):
            if base[side]["choice"] == "correct":
                for j in layers:
                    if j in st.attn and j in st.mlp:
                        bag["m1"].append(
                            dict(
                                attn=st.attn[j][0, -1].detach().float().cpu(),
                                mlp=st.mlp[j][0, -1].detach().float().cpu(),
                                layer_norm=j / max(1, n_layers - 1),
                                family=meta["family"],
                            )
                        )

    if "M2_flow_gated_rope" in selected_methods and correct(base):
        probe_toks = prefix(ctx.tok, "code", False)
        logps = {}
        for off in (-eps, 0, eps):
            vals = []
            for tail in tails:
                prompt(ctx, tail, events, off)
                logits = ctx.forward(probe_toks, ctx.cache.get_seq_length()).logits[0, -1]
                vals.append(logits.float().log_softmax(-1))
            logps[off] = vals
        jq0 = float(phase_js(*logps[0]))
        jp0 = float(sum(phase_js(x, y) for x, y in zip(logps[-eps], logps[eps])) / 2.0)
        for st in pair:
            antag = antagonism_stats(st.attn, st.mlp)
            bag["m2"].append(joint_risk_feature(jq0, jp0, antag, st.pivot, st.final))

    if "M3b_bridge_flow" in selected_methods:
        for side, (tail, st) in enumerate(zip(tails, pair)):
            if base[side]["choice"] == "correct":
                rival_tail = tails[1 - side]
                gid = (meta["family"], meta["v"], meta["o"], meta["view"], side)
                bag["m3b"].extend(
                    collect_bridge_aug_rows(
                        ctx,
                        tail,
                        rival_tail,
                        st.pre,
                        events,
                        group_id=gid,
                        aug_offsets=(0, -step, step),
                    )
                )
    return bag


def fit_all_models(train_bags: list, selected_methods: list, seed: int, epochs: int):
    """Fit requested Flow Matching models from collected train bags."""
    states, info = {}, {}
    m1_rows = [r for b in train_bags for r in b.get("m1", [])]
    m2_rows = [r for b in train_bags for r in b.get("m2", [])]
    m3b_rows = [r for b in train_bags for r in b.get("m3b", [])]

    if "M1_antagonistic_flow" in selected_methods:
        st, meta = AntagonisticResidualFlow.fit(m1_rows, seed=seed, epochs=epochs)
        info["M1_antagonistic_flow"] = meta
        if st is not None:
            states["M1_antagonistic_flow"] = st

    if "M2_flow_gated_rope" in selected_methods:
        st, meta = FlowGatedSuffixRoPE.fit(m2_rows, seed=seed + 10, epochs=epochs)
        info["M2_flow_gated_rope"] = meta
        if st is not None:
            states["M2_flow_gated_rope"] = st

    if "M3b_bridge_flow" in selected_methods:
        st, meta = CounterfactualBridgeFlow.fit(m3b_rows, seed=seed + 20, epochs=epochs)
        info["M3b_bridge_flow"] = meta
        if st is not None:
            states["M3b_bridge_flow"] = st

    return states, info


def load_models(states: dict) -> dict:
    models = {}
    if "M1_antagonistic_flow" in states:
        models["M1_antagonistic_flow"] = AntagonisticResidualFlow(states["M1_antagonistic_flow"])
    if "M2_flow_gated_rope" in states:
        models["M2_flow_gated_rope"] = FlowGatedSuffixRoPE(states["M2_flow_gated_rope"])
    if "M3b_bridge_flow" in states:
        models["M3b_bridge_flow"] = CounterfactualBridgeFlow(states["M3b_bridge_flow"])
    return models


def evaluate_one(ctx, sample, selected_methods: list, models: dict, step: int, eps: int):
    """Run baseline and all selected mechanism methods on one paired example."""
    meta, ids, events, tasks = sample
    if ctx is not None:
        missing = (set(selected_methods) & set(TRAINED_METHODS)) - models.keys()
        if missing:
            raise ValueError(f"Unfitted methods: {sorted(missing)}")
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

    # M3: Parallel-Branch Virtual RoPE (with and without block-diagonal mask)
    if "M3_parallel_rope" in selected_methods:
        res_mask, d_mask = [], []
        res_nomask, d_nomask = [], []
        for tail, task in zip(tails, tasks):
            r1, dm1 = run_m3_parallel_rope(ctx, ids[0], cut, tail, events, task, block_diagonal=True)
            r2, dm2 = run_m3_parallel_rope(ctx, ids[0], cut, tail, events, task, block_diagonal=False)
            res_mask.append(r1)
            d_mask.append(dm1)
            res_nomask.append(r2)
            d_nomask.append(dm2)
        arms["M3_parallel_rope"] = res_mask
        arms["M3_parallel_rope_nomask"] = res_nomask
        diagnostics["M3_parallel_rope"] = d_mask

    # M6: Antagonism-Gated Late-MLP Damping (axis-only + full-vector ablation)
    if "M6_mlp_damping" in selected_methods:
        r_axis, r_full, d_m6 = [], [], []
        for side, (tail, task, st) in enumerate(zip(tails, tasks, pair)):
            if st is None:
                r_axis.append(base[side])
                r_full.append(base[side])
                d_m6.append(None)
                continue
            ra, da = run_m6_mlp_damping(ctx, tail, st.pre, task, axis_only=True)
            rf, _ = run_m6_mlp_damping(ctx, tail, st.pre, task, axis_only=False)
            r_axis.append(ra)
            r_full.append(rf)
            d_m6.append(da)
        arms["M6_mlp_damping"] = r_axis
        arms["M6_mlp_damping_full"] = r_full
        diagnostics["M6_mlp_damping"] = d_m6

    # M7: Jq-Adaptive Counterfactual Neutral-Query Debiasing (residual + logits)
    if "M7_neutral_debias" in selected_methods:
        r_res, r_log, d_m7 = [], [], []
        for side, (tail, task, st) in enumerate(zip(tails, tasks, pair)):
            if st is None:
                r_res.append(base[side])
                r_log.append(base[side])
                d_m7.append(None)
                continue
            rival_tail = tails[1 - side]
            rr, dr = run_m7_neutral_debias(ctx, tail, st.pre, task, rival_tail=rival_tail, mode="residual")
            rl, _ = run_m7_neutral_debias(ctx, tail, st.pre, task, rival_tail=rival_tail, mode="logits")
            r_res.append(rr)
            r_log.append(rl)
            d_m7.append(dr)
        arms["M7_neutral_debias"] = r_res
        arms["M7_neutral_debias_logits"] = r_log
        diagnostics["M7_neutral_debias"] = d_m7

    # M1: Attn-MLP Antagonistic Residual Flow
    if "M1_antagonistic_flow" in selected_methods:
        r_m1, d_m1 = [], []
        for side, (tail, task, st) in enumerate(zip(tails, tasks, pair)):
            if st is None:
                r_m1.append(base[side])
                d_m1.append(None)
                continue
            rm, dm = run_m1_antagonistic_flow(ctx, tail, st.pre, task, models["M1_antagonistic_flow"])
            r_m1.append(rm)
            d_m1.append(dm)
        arms["M1_antagonistic_flow"] = r_m1
        diagnostics["M1_antagonistic_flow"] = d_m1

    # M2: Flow-Gated Reversible Suffix RoPE
    if "M2_flow_gated_rope" in selected_methods:
        r_m2, d_m2 = run_m2_flow_gated_rope(
            ctx, tails, events, tasks, list(base), list(pair),
            models["M2_flow_gated_rope"], step=step, eps=eps,
        )
        arms["M2_flow_gated_rope"] = r_m2
        diagnostics["M2_flow_gated_rope"] = d_m2

    # M3b: Counterfactual Bridge Flow
    if "M3b_bridge_flow" in selected_methods:
        r_m3b, d_m3b = [], []
        for side, (tail, task, st) in enumerate(zip(tails, tasks, pair)):
            if st is None:
                r_m3b.append(base[side])
                d_m3b.append(None)
                continue
            rb, db = run_m3b_bridge_flow(
                ctx, tail, tails[1 - side], st.pre, task, models["M3b_bridge_flow"]
            )
            r_m3b.append(rb)
            d_m3b.append(db)
        arms["M3b_bridge_flow"] = r_m3b
        diagnostics["M3b_bridge_flow"] = d_m3b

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


def summarize_methods(rows: list, arms: list, num_families: int):
    """Family-level paired bootstrap + cross-order all-4-correct (stage-dependent) summary."""
    boot = np.random.default_rng(2578198).multinomial(
        num_families, np.full(num_families, 1.0 / num_families), size=5000
    )
    groups = defaultdict(list)
    lookup = defaultdict(dict)
    table = []
    grid = defaultdict(set)
    for row in rows:
        m = row["meta"]
        view = m["view"]
        key = (m["v"], m["o"], view)
        if view not in VIEWS or key in grid[m["family"]]:
            raise ValueError(f"Invalid or duplicate cell {m['family']} {key}")
        grid[m["family"]].add(key)
        groups[view].append(row)
        lookup[m["family"], m["v"], m["o"]][view] = row
        for arm in arms:
            a, b = row["arms"][arm]
            table.append(
                dict(
                    family=m["family"],
                    v=m["v"],
                    o=m["o"],
                    view=view,
                    source_early=m.get("source"),
                    arm=arm,
                    early=a["choice"],
                    late=b["choice"],
                    both_correct=wins([a, b]),
                    eligible=row.get("eligible"),
                    early_mark=int(a["mark"]),
                    late_mark=int(b["mark"]),
                    early_flag=int(a["flag"]),
                    late_flag=int(b["flag"]),
                )
            )

    if len(grid) != num_families or len(set(map(frozenset, grid.values()))) != 1:
        raise ValueError("Missing or unbalanced families")
    views_out = {}
    for view in VIEWS:
        group = sorted(groups[view], key=lambda r: tuple(r["meta"][k] for k in ("family", "v", "o")))
        if not group:
            continue
        counts, values = {}, {}
        for arm in arms:
            outcomes = [r["arms"][arm] for r in group]
            calls = [x for p in outcomes for x in p]
            counts[arm] = dict(
                pairs=len(group),
                both_correct=sum(map(wins, outcomes)),
                both_late=None if view.startswith("clean") else sum(map(both_late, outcomes)),
                flag_correct=sum(x["flag"] for x in calls),
                mark_correct=sum(x["mark"] for x in calls),
                **{k: sum(x["choice"] == k for x in calls) for k in ("correct", "rival", "other", "invalid")},
            )
            values[arm] = np.array(list(map(wins, outcomes))).reshape(num_families, -1)
        views_out[view] = dict(
            eligible_pairs=sum(bool(r.get("eligible")) for r in group),
            boundary_calls=sum(b is not None for r in group for b in r.get("boundaries", [])),
            counts=counts,
            paired={
                f"{a}-base": paired(values[a], values["base"], boot)
                for a in arms
                if a != "base"
            },
        )

    # Cross-order all-4-correct on Back (pairs sharing same family & v across o in {1, -1})
    back_quads = defaultdict(dict)
    for row in groups.get("back", []):
        m = row["meta"]
        back_quads[m["family"], m["v"]][m["o"]] = row
    complete_quads = [q for q in back_quads.values() if 1 in q and -1 in q]
    cross_order = {}
    for arm in arms:
        all4 = sum(
            1 for q in complete_quads
            if wins(q[1]["arms"][arm]) and wins(q[-1]["arms"][arm])
        )
        cross_order[arm] = dict(quads=len(complete_quads), all4_correct=all4)

    # Matched clean harm & join flag harm
    matched_arms = {a: dict(rescued=0, clean_harm=0, flag_harm=0) for a in arms}
    induced_total = 0
    clean_correct = 0
    join_flag_correct = 0
    for key, by_view in lookup.items():
        if "back" not in by_view:
            continue
        back_row = by_view["back"]
        for side, clean_name in ((0, "clean0"), (1, "clean1")):
            if clean_name not in by_view:
                continue
            c_row = by_view[clean_name]
            if c_row["arms"]["base"][side]["choice"] == "correct":
                clean_correct += 1
                is_induced = back_row["arms"]["base"][side]["choice"] == "rival"
                if is_induced:
                    induced_total += 1
                for arm in arms:
                    if c_row["arms"][arm][side]["choice"] != "correct":
                        matched_arms[arm]["clean_harm"] += 1
                    if is_induced and back_row["arms"][arm][side]["choice"] == "correct":
                        matched_arms[arm]["rescued"] += 1
        if "join" in by_view:
            j_row = by_view["join"]
            for side in (0, 1):
                if j_row["arms"]["base"][side]["flag"]:
                    join_flag_correct += 1
                    for arm in arms:
                        if not j_row["arms"][arm][side]["flag"]:
                            matched_arms[arm]["flag_harm"] += 1

    summary = dict(
        views=views_out,
        cross_order_back=cross_order,
        matched=dict(
            induced_rivals=induced_total,
            clean_correct=clean_correct,
            join_flag_correct=join_flag_correct,
            arms=matched_arms,
        ),
    )
    return summary, table


def write_report(folder: Path, rows: list, arms: list, num_families: int, extra_meta: dict):
    expected = {(f, v, o, view) for f in range(num_families)
                for v, o in cells(extra_meta["stage"]) for view in VIEWS}
    actual = {tuple(row["meta"][k] for k in ("family", "v", "o", "view")) for row in rows}
    if actual != expected or any(set(row["arms"]) != set(arms) for row in rows):
        raise ValueError("Incomplete stage grid or mismatched evaluation arms")
    summary, table = summarize_methods(rows, arms, num_families)
    summary.update(extra_meta)
    dump(folder / "summary.json", summary)
    if table:
        csv_path = folder / "pairs.csv"
        tmp = csv_path.with_suffix(".partial")
        with tmp.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        tmp.replace(csv_path)
    return summary
