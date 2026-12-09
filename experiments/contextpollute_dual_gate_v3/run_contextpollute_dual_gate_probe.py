#!/usr/bin/env python3
"""Stage 0 Dual-Gate Probe v3 for ContextPollute-Bench.

Upgrades over v2:
  1. Default `--max-length 16384` (recovers the ~438 long-context trajectories
     dropped at 6144 in val.jsonl, giving +64% more training data).
  2. Strict `provenance.seed_id`-grouped 5-fold CV (zero source-trajectory leakage)
     and exports `dual_gate_oof_bundles.pt` (5 per-fold bundles) alongside full-val
     `dual_gate_bundle.pt` so BOTH `val.jsonl` (strict OOF) and `test_ood_600.jsonl`
     are evaluated with zero leakage.
  3. Auto-selects 7 evenly spaced mid-to-late layers if `--layers` is omitted,
     supporting Qwen3-1.7B (28L), Qwen3-4B (36L), and Qwen3-8B (36L) seamlessly.
"""

from __future__ import annotations

import argparse
import bisect
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    sorted_scores = y_score[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    return (float(inv_ranks[pos_mask].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fit_l2_logistic(
    X: torch.Tensor,
    y: torch.Tensor,
    l2_reg: float = 5.0,
    max_iter: int = 200,
) -> Tuple[torch.Tensor, float]:
    Xf = X.detach().to(dtype=torch.float32, device="cpu")
    yf = y.detach().to(dtype=torch.float32, device="cpu").view(-1)
    n, d = Xf.shape
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = Xf @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yf)
        loss = loss + 0.5 * (l2_reg / max(n, 1)) * torch.sum(w * w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().clone(), float(b.detach().item())


def build_interaction_features(h_query: torch.Tensor, h_msg: torch.Tensor) -> torch.Tensor:
    hq = F.normalize(h_query.to(torch.float32), p=2, dim=-1)
    hm = F.normalize(h_msg.to(torch.float32), p=2, dim=-1)
    return torch.cat([hq, hm, hq - hm, hq * hm], dim=-1)


def build_receipt_features(
    h_query: torch.Tensor,
    h_msg: torch.Tensor,
    h_ctx_mean: Optional[torch.Tensor] = None,
    rel_pos: float | torch.Tensor = 0.5,
    mode: str = "domain_invariant",
) -> torch.Tensor:
    if mode == "full_4d":
        return build_interaction_features(h_query, h_msg)
    if mode != "domain_invariant":
        raise ValueError(f"Unsupported receipt feature mode: {mode}")

    hq = F.normalize(h_query.to(torch.float32), p=2, dim=-1)
    hm = F.normalize(h_msg.to(torch.float32), p=2, dim=-1)
    hc = hm if h_ctx_mean is None else F.normalize(h_ctx_mean.to(torch.float32), p=2, dim=-1)

    cos_qm = (hq * hm).sum(dim=-1, keepdim=True)
    cos_mc = (hm * hc).sum(dim=-1, keepdim=True)
    if isinstance(rel_pos, torch.Tensor):
        rp = rel_pos.to(dtype=torch.float32, device=hq.device).view(*hq.shape[:-1], 1)
    else:
        rp = torch.full((*hq.shape[:-1], 1), float(rel_pos), dtype=torch.float32, device=hq.device)
    return torch.cat([hq - hm, hq * hm, hm - hc, cos_qm, cos_mc, rp], dim=-1)


def extract_seed_id(row: Dict[str, Any], fallback_idx: int = 0) -> str:
    """Extract source-trajectory seed_id for leakage-free K-fold grouping."""
    prov = row.get("provenance") or {}
    if prov.get("seed_id") is not None:
        return str(prov["seed_id"])
    rid = str(row.get("id") or f"sample_{fallback_idx}")
    if "_c" in rid:
        return rid.split("_c", 1)[0]
    return rid


def auto_select_layers(num_layers: int) -> List[int]:
    """Select 7 evenly spaced layers spanning ~22% to ~90% depth (supports 1.7B/4B/8B)."""
    fracs = [0.22, 0.33, 0.44, 0.56, 0.67, 0.78, 0.89]
    chosen = sorted({min(max(int(round(f * num_layers)), 1), num_layers - 1) for f in fracs})
    return chosen


def strip_historical_thinking(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            m["content"] = _THINK_RE.sub("", m["content"]).strip()
        out.append(m)
    return out


def render_chat(
    tok: Any,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    clean = strip_historical_thinking(messages)
    try:
        return tok.apply_chat_template(
            clean,
            tools=tools or None,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            clean,
            tools=tools or None,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
        )


def locate_inserted_message_span(
    orig_msgs: List[Dict[str, Any]],
    poll_msgs: List[Dict[str, Any]],
    source_span: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int]:
    rp = (source_span or {}).get("rule_params") or {}
    ins = rp.get("insert_idx")
    ilen = rp.get("injection_len")
    if (
        isinstance(ins, int)
        and isinstance(ilen, int)
        and ilen > 0
        and 0 <= ins
        and ins + ilen <= len(poll_msgs)
        and poll_msgs[:ins] + poll_msgs[ins + ilen :] == orig_msgs
    ):
        return ins, ins + ilen

    i = 0
    while i < len(orig_msgs) and i < len(poll_msgs) and orig_msgs[i] == poll_msgs[i]:
        i += 1
    j = 0
    while (
        j < len(orig_msgs) - i
        and j < len(poll_msgs) - i
        and orig_msgs[len(orig_msgs) - 1 - j] == poll_msgs[len(poll_msgs) - 1 - j]
    ):
        j += 1
    return i, len(poll_msgs) - j


def compute_message_token_spans(
    tok: Any,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    max_length: int = 0,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    full_text = render_chat(tok, messages, tools, add_generation_prompt=True)
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    full_ids: List[int] = enc["input_ids"]
    if max_length > 0 and len(full_ids) > max_length:
        return full_ids, [(0, 0)] * len(messages)

    offsets = enc.get("offset_mapping")
    if not offsets:
        spans: List[Tuple[int, int]] = []
        prev_len = 0
        for idx in range(len(messages)):
            prefix_text = render_chat(tok, messages[: idx + 1], tools, add_generation_prompt=False)
            cur_len = min(len(tok.encode(prefix_text, add_special_tokens=False)), len(full_ids))
            spans.append((prev_len, max(cur_len, prev_len)))
            prev_len = max(cur_len, prev_len)
        return full_ids, spans

    end_chars = [e for _, e in offsets]

    # Fast path 1: Qwen chat template wraps each message in <|im_start|>...<|im_end|>\n
    im_blocks = list(re.finditer(r"<\|im_start\|>.*?<\|im_end\|>\n?", full_text, re.DOTALL))
    if len(im_blocks) == len(messages):
        spans = []
        prev_tok = 0
        for m in im_blocks:
            cur_tok = bisect.bisect_left(end_chars, m.end())
            if cur_tok < len(offsets) and offsets[cur_tok][0] < m.end():
                cur_tok += 1
            cur_tok = min(cur_tok, len(full_ids))
            spans.append((prev_tok, max(cur_tok, prev_tok)))
            prev_tok = max(cur_tok, prev_tok)
        return full_ids, spans

    # Fast path 2: Llama-3 chat template wraps each message in <|start_header_id|>...<|eot_id|>/<|eom_id|>
    llama_blocks = list(re.finditer(r"<\|start_header_id\|>.*?(?:<\|eot_id\|>|<\|eom_id\|>)", full_text, re.DOTALL))
    if len(llama_blocks) == len(messages):
        spans = []
        prev_tok = 0
        for b_idx, m in enumerate(llama_blocks):
            blk_start = m.start()
            blk_end = m.end()
            # Llama-3.1/3.2 injects tool schemas into the first user message ("Given the following functions...").
            # Strip the tool-schema preamble so msg_spans[b_idx] covers ONLY the actual message tokens.
            blk_text = full_text[blk_start:blk_end]
            if messages[b_idx].get("role") == "user" and "Given the following functions" in blk_text:
                msg_content = str(messages[b_idx].get("content") or "").strip()
                if msg_content:
                    pos = full_text.rfind(msg_content, blk_start, blk_end)
                    if pos > blk_start:
                        blk_start = pos
            s_tok = bisect.bisect_left(end_chars, blk_start)
            if blk_start == m.start():
                s_tok = prev_tok
            e_tok = bisect.bisect_left(end_chars, blk_end)
            if e_tok < len(offsets) and offsets[e_tok][0] < blk_end:
                e_tok += 1
            e_tok = min(e_tok, len(full_ids))
            s_tok = min(max(s_tok, prev_tok), e_tok)
            spans.append((s_tok, e_tok))
            prev_tok = max(e_tok, prev_tok)
        return full_ids, spans

    spans = []
    prev_tok = 0
    for idx in range(len(messages)):
        try:
            prefix_text = render_chat(tok, messages[: idx + 1], tools, add_generation_prompt=False)
        except Exception:
            prefix_text = render_chat(tok, messages[: idx + 1], None, add_generation_prompt=False)
        c_end = len(prefix_text)
        cur_tok = bisect.bisect_left(end_chars, c_end)
        if cur_tok < len(offsets) and offsets[cur_tok][0] < c_end:
            cur_tok += 1
        cur_tok = min(cur_tok, len(full_ids))
        spans.append((prev_tok, max(cur_tok, prev_tok)))
        prev_tok = max(cur_tok, prev_tok)
    return full_ids, spans


def infer_is_call_sample(row: Dict[str, Any]) -> int:
    gt = row.get("gold_action") or row.get("ground_truth") or row.get("target") or {}
    decision = str(
        gt.get("decision")
        or row.get("decision_subtype")
        or row.get("expected_decision")
        or gt.get("action_type")
        or ""
    ).upper()
    if any(k in decision for k in ("CLARIFY", "ANSWER", "NO_CALL", "RESPOND", "UNSUPPORTED")):
        return 0
    if any(k in decision for k in ("CALL", "TOOL")):
        return 1
    if str(row.get("sample_kind") or "").lower() == "nocall":
        return 0
    if gt.get("tool_calls") or gt.get("tool_name") or row.get("expected_tool_calls"):
        return 1
    op = str((row.get("provenance") or {}).get("rule_op") or row.get("rule_op") or row.get("pollution_type") or "")
    if op in ("CLARIFY", "ANSWER_FROM_EVIDENCE", "UNSUPPORTED"):
        return 0
    return 1


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    for path in ("model.layers", "model.language_model.layers", "transformer.h", "layers"):
        cur: Any = model
        ok = True
        for part in path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)):
            return cur  # type: ignore[return-value]
    raise AttributeError("Could not locate decoder layers.")


def get_pre_mlp_module(layer: nn.Module) -> nn.Module:
    for name in ("post_attention_layernorm", "ln_2", "norm2"):
        if hasattr(layer, name):
            return getattr(layer, name)
    return layer


def assign_seed_folds(group_ids: Sequence[str], n_folds: int = 5, seed: int = 42) -> Dict[str, int]:
    """Deterministic mapping from seed_id -> fold_idx in [0, n_folds)."""
    unique_groups = sorted(set(group_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_groups)
    return {g: i % n_folds for i, g in enumerate(unique_groups)}


def kfold_oof_probe_with_folds(
    X: torch.Tensor,
    y: np.ndarray,
    group_ids: Sequence[str],
    fold_of: Dict[str, int],
    n_folds: int = 5,
    l2_reg: float = 5.0,
) -> Tuple[float, torch.Tensor, float, Dict[int, Tuple[torch.Tensor, float]]]:
    """Grouped K-fold OOF ROC-AUC, full-data refit, AND per-fold (w_f, b_f) trained on fold != f."""
    fold_arr = np.array([fold_of[g] for g in group_ids], dtype=np.int64)
    oof = np.zeros(len(y), dtype=np.float64)
    per_fold: Dict[int, Tuple[torch.Tensor, float]] = {}

    for f in range(n_folds):
        val = fold_arr == f
        tr = ~val
        if tr.sum() < 2 or len(set(y[tr].tolist())) < 2:
            continue
        w, b = fit_l2_logistic(X[tr], torch.tensor(y[tr], dtype=torch.float32), l2_reg=l2_reg)
        per_fold[f] = (w, b)
        if val.sum() > 0:
            oof[val] = (X[val] @ w + b).numpy()

    auc = compute_roc_auc(y, oof)
    w_full, b_full = fit_l2_logistic(X, torch.tensor(y, dtype=torch.float32), l2_reg=l2_reg)
    return round(float(auc), 4), w_full, b_full, per_fold


def run_probe(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in Path(args.data).open(encoding="utf-8") if line.strip()]
    if args.max_samples > 0 and len(rows) > args.max_samples:
        rng = random.Random(args.seed)
        rows = list(rows)
        rng.shuffle(rows)
        rows = rows[: args.max_samples]

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=args.local_files_only,
    ).eval()

    dec_layers = get_decoder_layers(model)
    if args.layers:
        target_layers = [l for l in args.layers if 0 <= l < len(dec_layers)]
    else:
        target_layers = auto_select_layers(len(dec_layers))
    if not target_layers:
        raise ValueError(f"No valid layers for model with {len(dec_layers)} layers.")
    print(f"[Stage0-v3] Model layers={len(dec_layers)}, probing layers={target_layers}, max_length={args.max_length}", flush=True)

    dec_X: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    dec_y: List[int] = []
    dec_gid: List[str] = []

    rcpt_X: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    rcpt_y: List[int] = []
    rcpt_gid: List[str] = []

    skipped_long = 0
    buf: Dict[int, torch.Tensor] = {}
    handles = []
    for l_idx in target_layers:
        mod = get_pre_mlp_module(dec_layers[l_idx])

        def _make_hook(li: int):
            def _h(_m, inp):
                if inp:
                    buf[li] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
            return _h

        handles.append(mod.register_forward_pre_hook(_make_hook(l_idx)))

    try:
        with torch.inference_mode():
            for idx, row in enumerate(rows):
                seed_id = extract_seed_id(row, fallback_idx=idx)
                orig_msgs = row["original_context"]
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))

                full_ids, msg_spans = compute_message_token_spans(
                    tok, poll_msgs, tools, max_length=args.max_length
                )
                if len(full_ids) < 2 or (args.max_length > 0 and len(full_ids) > args.max_length):
                    skipped_long += 1
                    continue

                buf.clear()
                t_ids = torch.tensor([full_ids], dtype=torch.long, device=model.device)
                model(input_ids=t_ids, use_cache=False, logits_to_keep=1)

                is_call = infer_is_call_sample(row)
                dec_y.append(is_call)
                dec_gid.append(seed_id)
                for l_idx in target_layers:
                    dec_X[l_idx].append(F.normalize(buf[l_idx][-1], p=2, dim=-1))

                cand_msgs: List[Tuple[int, int, int, int]] = []
                for m_idx, msg in enumerate(poll_msgs):
                    if msg.get("role") not in ("assistant", "tool"):
                        continue
                    ts, te = msg_spans[m_idx]
                    if te <= ts:
                        continue
                    cand_msgs.append((m_idx, ts, te, 1 if (ins_s <= m_idx < ins_e) else 0))

                if not cand_msgs:
                    continue

                n_cand = len(cand_msgs)
                for _, _, _, is_poll in cand_msgs:
                    rcpt_y.append(is_poll)
                    rcpt_gid.append(seed_id)

                for l_idx in target_layers:
                    h_seq = buf[l_idx]
                    hq = h_seq[-1]
                    hms = [h_seq[ts:te].mean(dim=0) for _, ts, te, _ in cand_msgs]
                    h_ctx_mean = torch.stack(hms, dim=0).mean(dim=0)
                    for c_rank, hm in enumerate(hms):
                        rel_pos = (c_rank + 1) / float(n_cand)
                        rcpt_X[l_idx].append(
                            build_receipt_features(
                                hq, hm, h_ctx_mean=h_ctx_mean, rel_pos=rel_pos, mode=args.receipt_feature_mode
                            )
                        )
                buf.clear()

                if (idx + 1) % 100 == 0:
                    print(f"[Stage0-v3] Processed {idx + 1}/{len(rows)} (skipped_long={skipped_long})...", flush=True)
    finally:
        for h in handles:
            h.remove()

    # Shared seed_id -> fold assignment across ALL input rows so skipped-long seeds still map cleanly
    all_seeds = sorted(
        set(dec_gid) | set(rcpt_gid) | {extract_seed_id(r, fallback_idx=i) for i, r in enumerate(rows)}
    )
    seed_to_fold = assign_seed_folds(all_seeds, n_folds=args.n_folds, seed=args.seed)

    dec_y_arr = np.array(dec_y, dtype=np.int64)
    rcpt_y_arr = np.array(rcpt_y, dtype=np.int64)

    dec_aucs: Dict[int, float] = {}
    rcpt_aucs: Dict[int, float] = {}
    dec_full: Dict[int, Tuple[torch.Tensor, float]] = {}
    rcpt_full: Dict[int, Tuple[torch.Tensor, float]] = {}
    dec_folds: Dict[int, Dict[int, Tuple[torch.Tensor, float]]] = {}
    rcpt_folds: Dict[int, Dict[int, Tuple[torch.Tensor, float]]] = {}

    for l_idx in target_layers:
        X_d = torch.stack(dec_X[l_idx], dim=0)
        d_auc, d_w, d_b, d_pf = kfold_oof_probe_with_folds(
            X_d, dec_y_arr, dec_gid, seed_to_fold, n_folds=args.n_folds, l2_reg=args.l2_reg
        )
        dec_aucs[l_idx] = d_auc
        dec_full[l_idx] = (d_w, d_b)
        dec_folds[l_idx] = d_pf

        X_r = torch.stack(rcpt_X[l_idx], dim=0)
        r_auc, r_w, r_b, r_pf = kfold_oof_probe_with_folds(
            X_r, rcpt_y_arr, rcpt_gid, seed_to_fold, n_folds=args.n_folds, l2_reg=args.l2_reg * 2.0
        )
        rcpt_aucs[l_idx] = r_auc
        rcpt_full[l_idx] = (r_w, r_b)
        rcpt_folds[l_idx] = r_pf

    best_dec_layer = max(dec_aucs, key=lambda k: dec_aucs[k])
    best_rcpt_layer = max(rcpt_aucs, key=lambda k: rcpt_aucs[k])

    summary = {
        "version": "v3",
        "model": str(args.model),
        "data": str(args.data),
        "receipt_feature_mode": args.receipt_feature_mode,
        "max_length": args.max_length,
        "l2_reg": args.l2_reg,
        "n_folds": args.n_folds,
        "n_unique_seeds": len(all_seeds),
        "n_samples_used": len(dec_y),
        "n_skipped_long": skipped_long,
        "n_call_samples": int(dec_y_arr.sum()),
        "n_non_call_samples": int((1 - dec_y_arr).sum()),
        "n_candidate_messages": len(rcpt_y),
        "n_polluted_messages": int(rcpt_y_arr.sum()),
        "decision_gate_layer_aucs": dec_aucs,
        "best_decision_layer": best_dec_layer,
        "best_decision_auc": dec_aucs[best_dec_layer],
        "receipt_gate_layer_aucs": rcpt_aucs,
        "best_receipt_layer": best_rcpt_layer,
        "best_receipt_auc": rcpt_aucs[best_rcpt_layer],
        "verdict_decision_gate": "GO" if dec_aucs[best_dec_layer] >= 0.85 else "CHECK",
        "verdict_receipt_gate": "GO" if rcpt_aucs[best_rcpt_layer] >= 0.80 else "CHECK",
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dual_gate_probe_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 1) Full-data bundle for strictly unseen OOD600 evaluation
    torch.save(
        {
            "version": "v3",
            "receipt_feature_mode": args.receipt_feature_mode,
            "decision_layer": best_dec_layer,
            "decision_weight": dec_full[best_dec_layer][0],
            "decision_bias": dec_full[best_dec_layer][1],
            "receipt_layer": best_rcpt_layer,
            "receipt_weight": rcpt_full[best_rcpt_layer][0],
            "receipt_bias": rcpt_full[best_rcpt_layer][1],
            "summary": summary,
        },
        out_dir / "dual_gate_bundle.pt",
    )

    # 2) Strict seed_id-disjoint 5-fold OOF bundles for leakage-free val1121 evaluation
    oof_folds_payload: Dict[int, Dict[str, Any]] = {}
    for f in range(args.n_folds):
        if f in dec_folds[best_dec_layer] and f in rcpt_folds[best_rcpt_layer]:
            oof_folds_payload[f] = {
                "decision_weight": dec_folds[best_dec_layer][0 + f][0],
                "decision_bias": dec_folds[best_dec_layer][0 + f][1],
                "receipt_weight": rcpt_folds[best_rcpt_layer][0 + f][0],
                "receipt_bias": rcpt_folds[best_rcpt_layer][0 + f][1],
            }

    torch.save(
        {
            "version": "v3_oof",
            "receipt_feature_mode": args.receipt_feature_mode,
            "decision_layer": best_dec_layer,
            "receipt_layer": best_rcpt_layer,
            "n_folds": args.n_folds,
            "seed_to_fold": seed_to_fold,
            "folds": oof_folds_payload,
            "summary": summary,
        },
        out_dir / "dual_gate_oof_bundles.pt",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 Dual-Gate Probe v3 (Seed-Grouped 5-Fold OOF)")
    ap.add_argument("--data", type=Path, required=True, help="ContextPollute val.jsonl (or train.jsonl)")
    ap.add_argument("--model", type=str, required=True, help="Local HF model path")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="Omit to auto-select 7 layers")
    ap.add_argument("--receipt-feature-mode", choices=["domain_invariant", "full_4d"], default="domain_invariant")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-samples", type=int, default=0, help="0 = use all rows")
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--l2-reg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--local-files-only", action="store_true", default=True)
    args = ap.parse_args()
    run_probe(args)


if __name__ == "__main__":
    main()
