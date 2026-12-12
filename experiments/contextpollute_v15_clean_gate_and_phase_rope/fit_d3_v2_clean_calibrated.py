#!/usr/bin/env python3
"""Fit D3-v2 Clean-Calibrated Gate + Stage-0.5 DialoguePresenceGate (Strict Zero-Leakage).

Extracts BOTH `polluted_context` (gt polluted spans=1, clean=0) AND `original_context` (all=0)
from `val.jsonl` (strict `seed_id`-grouped 5-fold CV so paired clean/polluted dialogues from the
same seed NEVER cross folds), trains `CleanCalibratedD3Gate` + `DialoguePresenceGate`, and
evaluates on unseen-tool OOD-600 (BOTH Polluted Span F1 AND Clean-View FP Trigger Rate Pareto curve).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from d3_v2_clean_calibrated import (
    CleanCalibratedD3Gate,
    DialoguePresenceGate,
    extract_presence_features,
    listwise_clean_calibrated_loss,
)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    _, bins, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[bins]
    u = ranks[y_true == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _extract_single_view(
    model: Any,
    tok: Any,
    msgs: Sequence[Dict[str, Any]],
    tools: Any,
    rcpt_layers: Sequence[int],
    buf: Dict[int, torch.Tensor],
    cap: List[bool],
    helpers: Dict[str, Any],
    *,
    is_clean: bool,
    ins_s: int,
    ins_e: int,
    seed_id: str,
    max_length: int,
) -> Dict[str, Any] | None:
    full_ids, msg_spans = helpers["compute_message_token_spans"](tok, msgs, tools, max_length=max_length)
    if max_length > 0 and len(full_ids) > max_length:
        raise ValueError(f"Prompt for seed {seed_id} exceeds --max-length ({len(full_ids)})")
    if len(full_ids) < 2:
        raise ValueError(f"Empty prompt for seed {seed_id}")
    prefix_len = len(full_ids) - 1
    buf.clear()
    cap[0] = True
    with torch.inference_mode():
        model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=model.device), use_cache=False, logits_to_keep=1)
    cap[0] = False
    h_list = [buf[li].clone() for li in rcpt_layers]
    buf.clear()

    cand_idx = []
    for m_i, msg in enumerate(msgs):
        if str(msg.get("role", "")).lower() in ("assistant", "tool") and m_i < len(msg_spans):
            ts, te = msg_spans[m_i]
            te = min(te, prefix_len)
            if te > ts:
                cand_idx.append((m_i, ts, te))
    if not cand_idx:
        return {"seed_id": seed_id, "is_clean_dialogue": is_clean, "labels": torch.empty(0)}

    hq_cat = torch.cat([F.normalize(h_list[i][-1], p=2, dim=-1) for i in range(len(rcpt_layers))], dim=-1)
    per_layer_means = [
        [F.normalize(h_list[i][ts:te].mean(dim=0), p=2, dim=-1) for _, ts, te in cand_idx]
        for i in range(len(rcpt_layers))
    ]
    hc_per_layer = [F.normalize(torch.stack(ms, dim=0).mean(dim=0), p=2, dim=-1) for ms in per_layer_means]
    hc_cat = torch.cat(hc_per_layer, dim=-1)

    hm_means, hm_lasts, labels, scalar_rows = [], [], [], []
    for r_i, (m_i, ts, te) in enumerate(cand_idx):
        m_vecs = [per_layer_means[i][r_i] for i in range(len(rcpt_layers))]
        l_vecs = [F.normalize(h_list[i][te - 1], p=2, dim=-1) for i in range(len(rcpt_layers))]
        q_vecs = [F.normalize(h_list[i][-1], p=2, dim=-1) for i in range(len(rcpt_layers))]
        hm_means.append(torch.cat(m_vecs, dim=-1))
        hm_lasts.append(torch.cat(l_vecs, dim=-1))
        sc = []
        for i in range(len(rcpt_layers)):
            sc.extend([
                float((q_vecs[i] * m_vecs[i]).sum().item()),
                float((m_vecs[i] * hc_per_layer[i]).sum().item()),
                float((q_vecs[i] * l_vecs[i]).sum().item()),
                float((l_vecs[i] * hc_per_layer[i]).sum().item()),
            ])
        sc.append((r_i + 1) / float(len(cand_idx)))
        scalar_rows.append(sc)
        labels.append(0 if is_clean else (1 if (ins_s <= m_i < ins_e) else 0))

    m_cnt = len(cand_idx)
    return {
        "seed_id": seed_id,
        "is_clean_dialogue": bool(is_clean),
        "hq": hq_cat.unsqueeze(0).expand(m_cnt, -1).contiguous(),
        "hm_mean": torch.stack(hm_means, dim=0),
        "hm_last": torch.stack(hm_lasts, dim=0),
        "hc": hc_cat.unsqueeze(0).expand(m_cnt, -1).contiguous(),
        "scalars": torch.tensor(scalar_rows, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def extract_paired_records(
    model: Any,
    tok: Any,
    rows: Sequence[Dict[str, Any]],
    rcpt_layers: Sequence[int],
    helpers: Dict[str, Any],
    *,
    max_length: int = 16384,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    dec_layers = helpers["get_decoder_layers"](model)
    buf: Dict[int, torch.Tensor] = {}
    cap = [False]
    handles = []
    for li in rcpt_layers:
        mod = helpers["get_pre_mlp_module"](dec_layers[li])
        def _mk(lid: int):
            def _h(_m, inp):
                if cap[0] and inp:
                    buf[lid] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
            return _h
        handles.append(mod.register_forward_pre_hook(_mk(li)))

    poll_recs: List[Dict[str, Any]] = []
    clean_recs: List[Dict[str, Any]] = []
    try:
        for idx, row in enumerate(rows):
            orig_msgs = row["original_context"]
            poll_msgs = row["polluted_context"]
            tools = row.get("current_tools") or row.get("tools") or None
            seed_id = str(helpers["extract_seed_id"](row, fallback_idx=idx))
            ins_s, ins_e = helpers["locate_inserted_message_span"](orig_msgs, poll_msgs, row.get("source_span"))

            rp = _extract_single_view(
                model, tok, poll_msgs, tools, rcpt_layers, buf, cap, helpers,
                is_clean=False, ins_s=ins_s, ins_e=ins_e, seed_id=seed_id, max_length=max_length,
            )
            if rp is not None:
                poll_recs.append(rp)

            rc = _extract_single_view(
                model, tok, orig_msgs, tools, rcpt_layers, buf, cap, helpers,
                is_clean=True, ins_s=-1, ins_e=-1, seed_id=seed_id, max_length=max_length,
            )
            if rc is not None:
                clean_recs.append(rc)

            if (idx + 1) % 200 == 0:
                print(f"[D3-v2] Extracted {idx + 1}/{len(rows)} pairs (poll={len(poll_recs)}, clean={len(clean_recs)})...", flush=True)
    finally:
        for h in handles:
            h.remove()
    return poll_recs, clean_recs


def train_d3_v2_and_presence(
    train_recs: Sequence[Dict[str, Any]],
    d_model: int,
    n_layers: int,
    *,
    rank: int = 64,
    epochs: int = 14,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    lambda_clean: float = 1.8,
    clean_max_margin: float = 0.6,
    seed: int = 42,
) -> Tuple[CleanCalibratedD3Gate, DialoguePresenceGate]:
    train_recs = [r for r in train_recs if r["labels"].numel()]
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gate = CleanCalibratedD3Gate(d_model, n_layers=n_layers, rank=rank).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=weight_decay)

    gate.train()
    for _ in range(epochs):
        perm = torch.randperm(len(train_recs)).tolist()
        for i in perm:
            r = train_recs[i]
            opt.zero_grad()
            logits = gate(
                r["hq"].to(device),
                r["hm_mean"].to(device),
                r["hm_last"].to(device),
                r["hc"].to(device),
                r["scalars"].to(device),
            )
            loss = listwise_clean_calibrated_loss(
                logits,
                r["labels"].to(device),
                is_clean_dialogue=r["is_clean_dialogue"],
                lambda_clean=lambda_clean,
                clean_max_margin=clean_max_margin,
            )
            loss.backward()
            opt.step()

    # Stage-0.5 PresenceGate trained on frozen D3-v2 score distribution features
    gate.eval()
    xs, ys = [], []
    with torch.inference_mode():
        for r in train_recs:
            logits = gate(
                r["hq"].to(device),
                r["hm_mean"].to(device),
                r["hm_last"].to(device),
                r["hc"].to(device),
                r["scalars"].to(device),
            )
            xs.append(extract_presence_features(logits, r["scalars"].to(device)).cpu())
            ys.append(0.0 if r["is_clean_dialogue"] else 1.0)

    X = torch.stack(xs, dim=0).to(device)
    Y = torch.tensor(ys, dtype=torch.float32, device=device)
    pres = DialoguePresenceGate(in_dim=X.shape[-1], hidden=24).to(device)
    opt_p = torch.optim.AdamW(pres.parameters(), lr=5e-3, weight_decay=1e-2)
    pres.train()
    for _ in range(150):
        opt_p.zero_grad()
        l_p = pres(X)
        # Weight clean negatives slightly higher to protect Clean-View zero-harm
        w = torch.where(Y < 0.5, torch.full_like(Y, lambda_clean), torch.ones_like(Y))
        loss_p = F.binary_cross_entropy_with_logits(l_p, Y, weight=w)
        loss_p.backward()
        opt_p.step()

    return gate.cpu().eval(), pres.cpu().eval()


def score_records(gate, pres, records):
    scores = []
    with torch.inference_mode():
        for r in records:
            if not r["labels"].numel():
                scores.append((np.empty(0), r["labels"].numpy(), 0.0))
                continue
            logits = gate(r["hq"], r["hm_mean"], r["hm_last"], r["hc"], r["scalars"])
            p_pres = torch.sigmoid(pres(extract_presence_features(logits, r["scalars"]))).item()
            scores.append((torch.sigmoid(logits).numpy(), r["labels"].numpy(), p_pres))
    return scores


def eval_split(gate, pres, poll_recs, clean_recs, **kwargs):
    return evaluate_scores(score_records(gate, pres, poll_recs), score_records(gate, pres, clean_recs), **kwargs)


def evaluate_scores(poll_dialogues, clean_scores, *, d3_thresh=0.50,
                    pres_thresholds=(0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)):
    clean_dialogues = [(p, presence) for p, _, presence in clean_scores]
    poll_scores_all = [p for p, _, _ in poll_dialogues]
    poll_labels_all = [y for _, y, _ in poll_dialogues]
    y_all = np.concatenate(poll_labels_all) if poll_labels_all else np.array([])
    s_all = np.concatenate(poll_scores_all) if poll_scores_all else np.array([])
    turn_auc = _roc_auc(y_all, s_all)

    pres_y = np.array([1] * len(poll_dialogues) + [0] * len(clean_dialogues))
    pres_s = np.array([x[2] for x in poll_dialogues] + [x[1] for x in clean_dialogues])
    pres_auc = _roc_auc(pres_y, pres_s)

    pareto: Dict[str, Any] = {}
    for pt in pres_thresholds:
        tp = fp = fn = 0
        poll_trig = 0
        for probs, y, p_pres in poll_dialogues:
            pred = (probs >= d3_thresh) & (p_pres >= pt)
            if pred.any():
                poll_trig += 1
            tp += int(((pred == 1) & (y == 1)).sum())
            fp += int(((pred == 1) & (y == 0)).sum())
            fn += int(((pred == 0) & (y == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)

        clean_fp_cnt = sum(1 for probs, p_pres in clean_dialogues if (p_pres >= pt) and (probs >= d3_thresh).any())
        clean_fp_rate = clean_fp_cnt / max(1, len(clean_dialogues))
        pareto[f"{pt:.2f}"] = {
            "poll_f1": round(f1 * 100.0, 2),
            "poll_prec": round(prec * 100.0, 2),
            "poll_rec": round(rec * 100.0, 2),
            "poll_trigger_rate": round(poll_trig / max(1, len(poll_dialogues)) * 100.0, 2),
            "clean_fp_trigger_rate": round(clean_fp_rate * 100.0, 2),
        }

    return {
        "n_poll_dialogues": len(poll_dialogues),
        "n_clean_dialogues": len(clean_dialogues),
        "turn_auc": round(turn_auc * 100.0, 2),
        "presence_auc": round(pres_auc * 100.0, 2),
        "pareto": pareto,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-data", type=str, default="third_party/Contextpollute/data/val.jsonl")
    p.add_argument("--ood-data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=str, required=True, help="Existing v4_method_bundle.pt (to reuse rcpt_layers)")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--lambda-clean", type=float, default=1.8)
    p.add_argument("--clean-max-margin", type=float, default=0.6)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    from run_contextpollute_dual_gate_probe import (
        assign_seed_folds,
        compute_message_token_spans,
        extract_seed_id,
        get_decoder_layers,
        get_pre_mlp_module,
        locate_inserted_message_span,
    )

    helpers = {
        "compute_message_token_spans": compute_message_token_spans,
        "extract_seed_id": extract_seed_id,
        "get_decoder_layers": get_decoder_layers,
        "get_pre_mlp_module": get_pre_mlp_module,
        "locate_inserted_message_span": locate_inserted_message_span,
    }

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    rcpt_layers = [int(x) for x in bundle.get("receipt_layers", bundle.get("rcpt_layers"))]
    val_rows = [json.loads(l) for l in Path(args.val_data).open(encoding="utf-8") if l.strip()]
    ood_rows = [json.loads(l) for l in Path(args.ood_data).open(encoding="utf-8") if l.strip()]

    val_seeds = {extract_seed_id(r, i) for i, r in enumerate(val_rows)}
    ood_seeds = {extract_seed_id(r, i) for i, r in enumerate(ood_rows)}
    if val_seeds & ood_seeds:
        raise ValueError("Shared source trajectories between validation and OOD")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=True,
    )
    model.eval()
    d_model = int(model.config.hidden_size)

    t0 = time.perf_counter()
    val_poll, val_clean = extract_paired_records(model, tok, val_rows, rcpt_layers, helpers, max_length=args.max_length)
    ood_poll, ood_clean = extract_paired_records(model, tok, ood_rows, rcpt_layers, helpers, max_length=args.max_length)
    del model
    torch.cuda.empty_cache()

    # Strict seed_id-grouped 5-fold CV (clean + polluted of same seed stay in same fold)
    fold_of = assign_seed_folds([r["seed_id"] for r in val_poll], n_folds=5, seed=42)
    all_val = val_poll + val_clean

    fold_states, pres_fold_states = {}, {}
    oof_poll_preds, oof_clean_preds = [], []
    for f in range(5):
        tr = [r for r in all_val if fold_of[r["seed_id"]] != f]
        vp = [r for r in val_poll if fold_of[r["seed_id"]] == f]
        vc = [r for r in val_clean if fold_of[r["seed_id"]] == f]
        g_f, p_f = train_d3_v2_and_presence(
            tr, d_model, len(rcpt_layers), rank=args.rank, epochs=args.epochs,
            lambda_clean=args.lambda_clean, clean_max_margin=args.clean_max_margin, seed=42 + f,
        )
        fold_states[f] = g_f.state_dict()
        pres_fold_states[f] = p_f.state_dict()
        oof_poll_preds.extend(score_records(g_f, p_f, vp))
        oof_clean_preds.extend(score_records(g_f, p_f, vc))
        print(f"[D3-v2] completed fold {f + 1}/5", flush=True)

    # Fit full gate on all val (polluted + clean)
    full_gate, full_pres = train_d3_v2_and_presence(
        all_val, d_model, len(rcpt_layers), rank=args.rank, epochs=args.epochs,
        lambda_clean=args.lambda_clean, clean_max_margin=args.clean_max_margin, seed=42,
    )
    oof_eval = evaluate_scores(oof_poll_preds, oof_clean_preds)
    points = oof_eval["pareto"]
    feasible = [pt for pt in points if points[pt]["clean_fp_trigger_rate"] <= 10.0]
    # If no point meets the limit, minimize clean FP before maximizing F1.
    best = min(feasible or points, key=lambda pt: (
        0 if feasible else points[pt]["clean_fp_trigger_rate"],
        -points[pt]["poll_f1"], points[pt]["clean_fp_trigger_rate"], float(pt)))
    best_pt = float(best)
    ood_eval = eval_split(full_gate, full_pres, ood_poll, ood_clean)
    ood_eval.update(threshold_source="validation_pooled_oof", recommended_presence_threshold=best_pt,
                    oof_clean_limit_met=bool(feasible), validation_oof=oof_eval,
                    val_seed_count=len(val_seeds), ood_seed_count=len(ood_seeds), shared_seed_count=0)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "d3_v2_clean_calibrated",
            "d_model": d_model,
            "rcpt_layers": rcpt_layers,
            "rank": args.rank,
            "full_state": full_gate.state_dict(),
            "presence_full_state": full_pres.state_dict(),
            "fold_states": fold_states,
            "presence_fold_states": pres_fold_states,
            "fold_of": fold_of,
            "recommended_presence_threshold": best_pt,
            "ood_eval": ood_eval,
        },
        out_path,
    )

    summary_lines = [
        f"=== D3-v2 Clean-Calibrated + PresenceGate Summary ({time.perf_counter() - t0:.1f}s) ===",
        f"Model: {args.model} | rcpt_layers={rcpt_layers} | lambda_clean={args.lambda_clean}",
        f"OOD-600 Turn AUC: {ood_eval['turn_auc']:.2f}% | Dialogue Presence AUC: {ood_eval['presence_auc']:.2f}%",
        f"Recommended Presence Threshold: {best_pt:.2f}",
        "",
        "OOD-600 Pareto Curve (D3 threshold = 0.50):",
        f"{'PresThresh':>10s} | {'Poll_F1':>7s} | {'Poll_P':>7s} | {'Poll_R':>7s} | {'PollTrig':>8s} | {'CleanFP':>8s}",
        "-" * 62,
    ]
    for pt_s, st in ood_eval["pareto"].items():
        summary_lines.append(
            f"{pt_s:>10s} | {st['poll_f1']:6.2f}% | {st['poll_prec']:6.2f}% | {st['poll_rec']:6.2f}% | {st['poll_trigger_rate']:7.2f}% | {st['clean_fp_trigger_rate']:7.2f}%"
        )
    summary_txt = "\n".join(summary_lines)
    print(summary_txt, flush=True)
    out_path.with_suffix(".summary.txt").write_text(summary_txt + "\n", encoding="utf-8")
    out_path.with_suffix(".summary.json").write_text(json.dumps(ood_eval, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
