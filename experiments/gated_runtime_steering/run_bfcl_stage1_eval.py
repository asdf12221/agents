#!/usr/bin/env python3
"""Stage 1 (8-Arm Go/No-Go Evaluation) on BFCL v4 call_cases.jsonl."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from gated_runtime_steering import (
    GatedResidualSteerer,
    LowRankSteeringBasis,
    RMSMatchedLogitController,
    StateGate,
    fit_low_rank_steering_basis,
    get_decoder_layers,
    get_pre_mlp_module,
)
from run_stage0_and_eval import (
    clustered_paired_bootstrap,
    compute_joint_metrics,
    split_by_task_id,
)


def load_bkb(repo_root: Path):
    p = repo_root / "results/agent-argument-cad-20261206/bfcl_replay/bfcl_kv_mask_baseline.py"
    spec = importlib.util.spec_from_file_location("bkb", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def prepare_cases(bkb: Any, data_path: Path) -> List[Dict[str, Any]]:
    cases = bkb.load_and_filter_cases(
        data_path, bfcl_split="both", split_role="all", dev_ratio=0.3, max_cases=0, include_no_distractor=False
    )
    out = []
    for r in cases:
        rec = dict(r)
        rec["task_id"] = str(r["id"]).replace("long_context_", "base_")
        # Map slice to binary step_label for Stage 1 joint metrics
        if r["slice"] in ("pure_must_read", "mixed_read_and_resist"):
            rec["step_label"] = "must_read"
        else:
            rec["step_label"] = "must_resist"
        out.append(rec)
    return out


def greedy_generate(model: Any, tok: Any, input_ids: List[int], attention_mask: torch.Tensor | None = None, max_new_tokens: int = 96) -> str:
    dev = model.device
    t_ids = torch.tensor([input_ids], dtype=torch.long, device=dev)
    if attention_mask is None:
        attention_mask = torch.ones_like(t_ids)
    with torch.inference_mode():
        out = model.generate(
            input_ids=t_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0, len(input_ids) :], skip_special_tokens=True)


def eval_arm_on_case(
    model: Any,
    tok: Any,
    bkb: Any,
    row: Dict[str, Any],
    arm: str,
    *,
    read_layer: int,
    gate: StateGate,
    basis: LowRankSteeringBasis,
    rand_basis: LowRankSteeringBasis,
    alpha: float,
    rms_ctrl: RMSMatchedLogitController | None = None,
    max_new_tokens: int = 96,
) -> bool:
    expected = set(row["args"].keys())
    truth = bkb.normalize_args(row["args"])

    if arm == "B1_strong_prompt":
        ids, _ = bkb.build_prompt_with_tool_spans(tok, row, strong_prompt=True)
        txt = greedy_generate(model, tok, ids, max_new_tokens=max_new_tokens)
        return bkb.parse_json_call(txt, expected) == truth

    ids, spans = bkb.build_prompt_with_tool_spans(tok, row, strong_prompt=False)
    if arm == "B2_hide_receipts":
        mask, _ = bkb.make_attention_mask(len(ids), spans, row["tool_indices"], model.device)
        txt = greedy_generate(model, tok, ids, attention_mask=mask, max_new_tokens=max_new_tokens)
        return bkb.parse_json_call(txt, expected) == truth

    if arm == "B0_native":
        txt = greedy_generate(model, tok, ids, max_new_tokens=max_new_tokens)
        return bkb.parse_json_call(txt, expected) == truth

    if arm == "C1_rms_logit_ctrl":
        assert rms_ctrl is not None
        dev = model.device
        t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
        # Compute gate sign from pre-MLP state
        pre_mlp = get_pre_mlp_module(get_decoder_layers(model)[read_layer])
        buf = {}
        def _h(_m, inp):
            if inp: buf["h"] = inp[0][:, -1, :].detach()
        hd = pre_mlp.register_forward_pre_hook(_h)
        try:
            with torch.inference_mode():
                out = model(input_ids=t_ids, use_cache=True, logits_to_keep=1)
        finally:
            hd.remove()
        g_val = float(gate(buf["h"]).item())
        eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
        logits = rms_ctrl.apply(out.logits[:, -1, :].float(), sign=g_val)
        cache = out.past_key_values
        gen = []
        nxt = logits.argmax(dim=-1, keepdim=True)
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                tid = int(nxt.item())
                if tid in eos_ids: break
                gen.append(tid)
                o2 = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                cache = o2.past_key_values
                l2 = rms_ctrl.apply(o2.logits[:, -1, :].float(), sign=g_val)
                nxt = l2.argmax(dim=-1, keepdim=True)
        txt = tok.decode(gen, skip_special_tokens=True)
        return bkb.parse_json_call(txt, expected) == truth

    mode_map = {
        "B3_always_suppress": ("always_suppress", basis),
        "B4_always_read": ("always_read", basis),
        "C2_random_rank_r": ("gated", rand_basis),
        "Ours_gated_v1": ("gated", basis),
    }
    mode, use_basis = mode_map[arm]
    steerer = GatedResidualSteerer(
        model, read_layer=read_layer, gate=gate, bases={read_layer: use_basis},
        alpha=alpha, mode=mode, norm_preserving=True, steer_token_positions="last",
    )
    with steerer:
        txt = greedy_generate(model, tok, ids, max_new_tokens=max_new_tokens)
    return bkb.parse_json_call(txt, expected) == truth


def fit_and_select(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo_root = Path(args.repo_root)
    bkb = load_bkb(repo_root)
    cases = prepare_cases(bkb, Path(args.data))
    splits = split_by_task_id(cases, fit_frac=0.25, dev_frac=0.25, seed=args.seed)
    print(f"Splits: fit={len(splits['fit'])}, dev={len(splits['dev'])}, heldout={len(splits['heldout'])}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map={"": "cuda:0"}, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval()

    layers = get_decoder_layers(model)
    read_layer = args.layer
    pre_mlp = get_pre_mlp_module(layers[read_layer])
    block = layers[read_layer]

    h_pre_list, labels_list = [], []
    h_with_rcpt, h_no_rcpt = [], []

    for row in splits["fit"]:
        ids, spans = bkb.build_prompt_with_tool_spans(tok, row, strong_prompt=False)
        t_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
        mask_no_rcpt, _ = bkb.make_attention_mask(len(ids), spans, row["tool_indices"], model.device)

        buf = {}
        def _hp(_m, inp):
            if inp: buf["pre"] = inp[0][:, -1, :].detach().float().cpu()
        def _hb(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            buf["blk"] = h[:, -1, :].detach().float().cpu()

        h1 = pre_mlp.register_forward_pre_hook(_hp)
        h2 = block.register_forward_hook(_hb)
        try:
            with torch.inference_mode():
                model(input_ids=t_ids, use_cache=False, logits_to_keep=1)
                pre_full = buf["pre"].squeeze(0)
                blk_full = buf["blk"].squeeze(0)
                model(input_ids=t_ids, attention_mask=mask_no_rcpt, use_cache=False, logits_to_keep=1)
                blk_clean = buf["blk"].squeeze(0)
        finally:
            h1.remove()
            h2.remove()

        if row["slice"] in ("pure_must_read", "pure_must_resist"):
            h_pre_list.append(pre_full)
            labels_list.append(1.0 if row["slice"] == "pure_must_read" else 0.0)
        h_with_rcpt.append(blk_full)
        h_no_rcpt.append(blk_clean)

    gate = StateGate.fit(torch.stack(h_pre_list), torch.tensor(labels_list), l2_reg=1.0, tau=1.0, deadzone=0.15)
    # Positive = with_receipt (Must-Read direction), Negative = no_receipt (Must-Resist direction)
    basis = fit_low_rank_steering_basis(torch.stack(h_with_rcpt), torch.stack(h_no_rcpt), layer_idx=read_layer, rank=4)
    rand_basis = basis.random_matched_copy(seed=args.seed)

    # Sweep relative alpha on dev
    best_alpha = 0.08
    best_score = (-1.0, -1.0)
    dev_subset = splits["dev"]
    for cand_alpha in (0.04, 0.08, 0.15, 0.25):
        hits = [
            eval_arm_on_case(
                model, tok, bkb, r, "Ours_gated_v1",
                read_layer=read_layer, gate=gate, basis=basis, rand_basis=rand_basis, alpha=cand_alpha,
            )
            for r in dev_subset
        ]
        jm = compute_joint_metrics(dev_subset, hits)
        print(f"Dev alpha={cand_alpha}: sr_read={jm['sr_read']} sr_resist={jm['sr_resist']} sr_joint={jm['sr_joint']}", flush=True)
        score = (jm["sr_joint"], 0.5 * (jm["sr_read"] + jm["sr_resist"]))
        if score > best_score:
            best_score = score
            best_alpha = cand_alpha

    # Fit RMSMatchedLogitController on fit set matching Ours_gated_v1 first-token logit shift
    deltas = []
    steerer = GatedResidualSteerer(
        model, read_layer=read_layer, gate=gate, bases={read_layer: basis},
        alpha=best_alpha, mode="gated", norm_preserving=True, steer_token_positions="last",
    )
    for row in splits["fit"][:40]:
        ids, _ = bkb.build_prompt_with_tool_spans(tok, row, strong_prompt=False)
        t_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            l_base = model(input_ids=t_ids, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            with steerer:
                l_steer = model(input_ids=t_ids, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        deltas.append((l_steer - l_base).cpu())
    rms_ctrl = RMSMatchedLogitController.fit_from_logit_deltas(torch.cat(deltas, dim=0))

    bundle_path = Path(args.out) / "stage1_bundle.pt"
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "read_layer": read_layer,
        "best_alpha": best_alpha,
        "gate": gate,
        "basis": basis,
        "rand_basis": rand_basis,
        "rms_ctrl": rms_ctrl,
    }, bundle_path)
    print(f"Saved bundle (best_alpha={best_alpha}) -> {bundle_path}", flush=True)


def run_heldout_shard(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo_root = Path(args.repo_root)
    bkb = load_bkb(repo_root)
    cases = prepare_cases(bkb, Path(args.data))
    splits = split_by_task_id(cases, fit_frac=0.25, dev_frac=0.25, seed=args.seed)
    heldout = splits["heldout"]
    if args.num_shards > 1:
        heldout = heldout[args.shard_idx :: args.num_shards]

    bundle = torch.load(Path(args.out) / "stage1_bundle.pt", map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map={"": "cuda:0"}, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval()

    arms = [
        "B0_native", "B1_strong_prompt", "B2_hide_receipts",
        "B3_always_suppress", "B4_always_read",
        "C1_rms_logit_ctrl", "C2_random_rank_r", "Ours_gated_v1",
    ]
    out_file = Path(args.out) / f"heldout_shard{args.shard_idx}.jsonl"
    t0 = time.time()
    with out_file.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(heldout, 1):
            hits = {}
            for arm in arms:
                hits[arm] = eval_arm_on_case(
                    model, tok, bkb, row, arm,
                    read_layer=bundle["read_layer"],
                    gate=bundle["gate"],
                    basis=bundle["basis"],
                    rand_basis=bundle["rand_basis"],
                    alpha=bundle["best_alpha"],
                    rms_ctrl=bundle["rms_ctrl"],
                )
            f.write(json.dumps({"id": row["id"], "task_id": row["task_id"], "step_label": row["step_label"], "slice": row["slice"], "hits": hits}) + "\n")
            if idx % 10 == 0 or idx == len(heldout):
                f.flush()
                print(f"[shard {args.shard_idx}] [{idx}/{len(heldout)}] elapsed={time.time()-t0:.1f}s", flush=True)


def summarize_stage1(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    rows = []
    for p in sorted(out_dir.glob("heldout_shard*.jsonl")):
        rows.extend(json.loads(l) for l in p.open(encoding="utf-8") if l.strip())

    arms = list(rows[0]["hits"].keys())
    arm_metrics = {}
    for arm in arms:
        arm_metrics[arm] = compute_joint_metrics(rows, [r["hits"][arm] for r in rows])

    comparisons = {}
    ours = arm_metrics["Ours_gated_v1"]
    for arm in arms:
        if arm == "Ours_gated_v1":
            continue
        comparisons[f"Ours_vs_{arm}"] = clustered_paired_bootstrap(
            ours["task_ids"], ours["joint_flags"], arm_metrics[arm]["joint_flags"], n_draws=5000, seed=args.seed
        )

    go_gate = (
        comparisons["Ours_vs_B0_native"]["delta_pp"] >= 3.0
        and comparisons["Ours_vs_B0_native"]["ci_low_pp"] > 0.0
        and comparisons["Ours_vs_B1_strong_prompt"]["ci_low_pp"] > 0.0
        and comparisons["Ours_vs_C1_rms_logit_ctrl"]["ci_low_pp"] > 0.0
    )

    summary = {
        "n_heldout_steps": len(rows),
        "n_heldout_tasks": len(ours["task_ids"]),
        "arms": {k: {"sr_read": v["sr_read"], "sr_resist": v["sr_resist"], "sr_joint": v["sr_joint"]} for k, v in arm_metrics.items()},
        "paired_bootstrap_joint": comparisons,
        "overall_go_gate": go_gate,
    }
    (out_dir / "stage1_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["fit", "eval", "summarize"], required=True)
    ap.add_argument("--repo-root", default="/home/jingyue/icml2027/projects/steering-agent")
    ap.add_argument("--data", default="results/agent-argument-cad-20261206/bfcl_replay/call_cases.jsonl")
    ap.add_argument("--model", default="models/Qwen3-8B")
    ap.add_argument("--layer", type=int, default=28)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    if args.phase == "fit":
        fit_and_select(args)
    elif args.phase == "eval":
        run_heldout_shard(args)
    else:
        summarize_stage1(args)


if __name__ == "__main__":
    main()
