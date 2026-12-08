#!/usr/bin/env python3
"""Stage 0 Dual-Gate Probe v2 for ContextPollute-Bench (Domain-Invariant + Train-Fit).

Upgrades over v1:
  - Supports `--receipt-feature-mode domain_invariant` (default): drops raw
    domain-memorizing h_q / h_m coordinates and uses
    `[hq - hm, hq * hm, hm - h_ctx_mean, cos(hq, hm), cos(hm, h_ctx_mean), rel_pos]`
    to prevent OOD domain overfitting when transferring from train/val to test_ood_600.
  - Still supports `--receipt-feature-mode full_4d` for backward compatibility.
  - Fast single-tokenization offset_mapping span localization (zero repeated re-tokenization).
  - Designed to fit on ContextPollute `train.jsonl` so BOTH `val.jsonl` and
    `test_ood_600.jsonl` remain 100% strictly held-out.

Usage on node01 (single RTX 4090):
    CUDA_VISIBLE_DEVICES=0 python3 run_contextpollute_dual_gate_probe.py \
      --data /path/to/Contextpollute/data/train.jsonl \
      --model /path/to/Qwen3-4B \
      --receipt-feature-mode domain_invariant \
      --l2-reg 5.0 --max-samples 1500 \
      --out results/contextpollute_dual_gate_v2_qwen4b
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


# ---------------------------------------------------------------------------
# Statistical & Logistic Primitives (zero sklearn dependency)
# ---------------------------------------------------------------------------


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
    """Legacy 4*D interaction feature (backward compatibility with v1 bundles)."""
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
    """Build ReceiptGate features.

    Modes:
      - "domain_invariant" (v2 default, 3*D + 3):
        [hq - hm, hq * hm, hm - h_ctx_mean, cos(hq, hm), cos(hm, h_ctx_mean), rel_pos]
        Drops raw hq/hm coordinates to reduce domain-vocabulary overfitting on OOD.
      - "full_4d" (v1 legacy, 4*D):
        [hq, hm, hq - hm, hq * hm]
    """
    if mode == "full_4d":
        return build_interaction_features(h_query, h_msg)
    if mode != "domain_invariant":
        raise ValueError(f"Unsupported receipt feature mode: {mode}")

    hq = F.normalize(h_query.to(torch.float32), p=2, dim=-1)
    hm = F.normalize(h_msg.to(torch.float32), p=2, dim=-1)
    if h_ctx_mean is None:
        hc = hm
    else:
        hc = F.normalize(h_ctx_mean.to(torch.float32), p=2, dim=-1)

    cos_qm = (hq * hm).sum(dim=-1, keepdim=True)
    cos_mc = (hm * hc).sum(dim=-1, keepdim=True)
    if isinstance(rel_pos, torch.Tensor):
        rp = rel_pos.to(dtype=torch.float32, device=hq.device).view(*hq.shape[:-1], 1)
    else:
        rp = torch.full((*hq.shape[:-1], 1), float(rel_pos), dtype=torch.float32, device=hq.device)
    return torch.cat([hq - hm, hq * hm, hm - hc, cos_qm, cos_mc, rp], dim=-1)


# ---------------------------------------------------------------------------
# Chat Rendering & Fast Exact Message-Boundary Token Spans
# ---------------------------------------------------------------------------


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
    """Single-tokenization message span localization using offset_mapping."""
    full_text = render_chat(tok, messages, tools, add_generation_prompt=True)
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    full_ids: List[int] = enc["input_ids"]
    if max_length > 0 and len(full_ids) > max_length:
        return full_ids, [(0, 0)] * len(messages)

    offsets = enc.get("offset_mapping")
    if not offsets:
        # Fallback if slow tokenizer lacks offset_mapping
        spans: List[Tuple[int, int]] = []
        prev_len = 0
        for idx in range(len(messages)):
            prefix_text = render_chat(tok, messages[: idx + 1], tools, add_generation_prompt=False)
            cur_len = min(len(tok.encode(prefix_text, add_special_tokens=False)), len(full_ids))
            spans.append((prev_len, max(cur_len, prev_len)))
            prev_len = max(cur_len, prev_len)
        return full_ids, spans

    end_chars = [e for _, e in offsets]

    # Fast path: Qwen chat template wraps each message in <|im_start|>...<|im_end|>\n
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

    spans = []
    prev_tok = 0
    for idx in range(len(messages)):
        prefix_text = render_chat(tok, messages[: idx + 1], tools, add_generation_prompt=False)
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
    if any(k in decision for k in ("CLARIFY", "ANSWER", "NO_CALL", "RESPOND")):
        return 0
    if any(k in decision for k in ("CALL", "TOOL")):
        return 1
    if gt.get("tool_calls") or gt.get("tool_name") or row.get("expected_tool_calls"):
        return 1
    op = str((row.get("provenance") or {}).get("rule_op") or row.get("rule_op") or row.get("pollution_type") or "")
    if op in ("CLARIFY", "ANSWER_FROM_EVIDENCE"):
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


def kfold_oof_probe(
    X: torch.Tensor,
    y: np.ndarray,
    group_ids: Sequence[str],
    n_folds: int = 5,
    l2_reg: float = 5.0,
    seed: int = 42,
) -> Tuple[float, torch.Tensor, float]:
    unique_groups = sorted(set(group_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_groups)
    fold_of = {g: i % n_folds for i, g in enumerate(unique_groups)}
    fold_arr = np.array([fold_of[g] for g in group_ids], dtype=np.int64)

    oof = np.zeros(len(y), dtype=np.float64)
    for f in range(n_folds):
        val = fold_arr == f
        tr = ~val
        if tr.sum() < 2 or val.sum() == 0 or len(set(y[tr].tolist())) < 2:
            continue
        w, b = fit_l2_logistic(X[tr], torch.tensor(y[tr], dtype=torch.float32), l2_reg=l2_reg)
        oof[val] = (X[val] @ w + b).numpy()

    auc = compute_roc_auc(y, oof)
    w_full, b_full = fit_l2_logistic(X, torch.tensor(y, dtype=torch.float32), l2_reg=l2_reg)
    return round(float(auc), 4), w_full, b_full


# ---------------------------------------------------------------------------
# Main GPU Extraction & Dual-Gate Fitting
# ---------------------------------------------------------------------------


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
    target_layers = [l for l in args.layers if 0 <= l < len(dec_layers)]
    if not target_layers:
        raise ValueError(f"No valid layers in {args.layers} for model with {len(dec_layers)} layers.")

    dec_X: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    dec_y: List[int] = []
    dec_gid: List[str] = []

    rcpt_X: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    rcpt_y: List[int] = []
    rcpt_gid: List[str] = []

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
                sid = str(row.get("id") or f"sample_{idx}")
                orig_msgs = row["original_context"]
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))

                full_ids, msg_spans = compute_message_token_spans(
                    tok, poll_msgs, tools, max_length=args.max_length
                )
                if len(full_ids) < 2 or (args.max_length > 0 and len(full_ids) > args.max_length):
                    continue

                buf.clear()
                t_ids = torch.tensor([full_ids], dtype=torch.long, device=model.device)
                model(input_ids=t_ids, use_cache=False, logits_to_keep=1)

                is_call = infer_is_call_sample(row)
                dec_y.append(is_call)
                dec_gid.append(sid)
                for l_idx in target_layers:
                    dec_X[l_idx].append(F.normalize(buf[l_idx][-1], p=2, dim=-1))

                # Candidate historical assistant/tool messages
                cand_msgs: List[Tuple[int, int, int, int]] = []  # (m_idx, ts, te, is_polluted)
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
                for c_rank, (m_idx, ts, te, is_poll) in enumerate(cand_msgs):
                    rcpt_y.append(is_poll)
                    rcpt_gid.append(sid)

                for l_idx in target_layers:
                    h_seq = buf[l_idx]
                    hq = h_seq[-1]
                    hms = [h_seq[ts:te].mean(dim=0) for _, ts, te, _ in cand_msgs]
                    h_ctx_mean = torch.stack(hms, dim=0).mean(dim=0)
                    for c_rank, hm in enumerate(hms):
                        rel_pos = (c_rank + 1) / float(n_cand)
                        feat = build_receipt_features(
                            hq, hm, h_ctx_mean=h_ctx_mean, rel_pos=rel_pos, mode=args.receipt_feature_mode
                        )
                        rcpt_X[l_idx].append(feat)
                buf.clear()

                if (idx + 1) % 100 == 0:
                    print(f"[Stage0-v2] Processed {idx + 1}/{len(rows)} samples...", flush=True)
    finally:
        for h in handles:
            h.remove()

    dec_y_arr = np.array(dec_y, dtype=np.int64)
    rcpt_y_arr = np.array(rcpt_y, dtype=np.int64)

    dec_aucs: Dict[int, float] = {}
    rcpt_aucs: Dict[int, float] = {}
    dec_models: Dict[int, Tuple[torch.Tensor, float]] = {}
    rcpt_models: Dict[int, Tuple[torch.Tensor, float]] = {}

    for l_idx in target_layers:
        X_d = torch.stack(dec_X[l_idx], dim=0)
        d_auc, d_w, d_b = kfold_oof_probe(X_d, dec_y_arr, dec_gid, n_folds=5, l2_reg=args.l2_reg, seed=args.seed)
        dec_aucs[l_idx] = d_auc
        dec_models[l_idx] = (d_w, d_b)

        X_r = torch.stack(rcpt_X[l_idx], dim=0)
        r_auc, r_w, r_b = kfold_oof_probe(
            X_r, rcpt_y_arr, rcpt_gid, n_folds=5, l2_reg=args.l2_reg * 2.0, seed=args.seed
        )
        rcpt_aucs[l_idx] = r_auc
        rcpt_models[l_idx] = (r_w, r_b)

    best_dec_layer = max(dec_aucs, key=lambda k: dec_aucs[k])
    best_rcpt_layer = max(rcpt_aucs, key=lambda k: rcpt_aucs[k])

    summary = {
        "version": "v2",
        "model": str(args.model),
        "data": str(args.data),
        "receipt_feature_mode": args.receipt_feature_mode,
        "l2_reg": args.l2_reg,
        "n_samples_used": len(dec_y),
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
    torch.save(
        {
            "version": "v2",
            "receipt_feature_mode": args.receipt_feature_mode,
            "decision_layer": best_dec_layer,
            "decision_weight": dec_models[best_dec_layer][0],
            "decision_bias": dec_models[best_dec_layer][1],
            "receipt_layer": best_rcpt_layer,
            "receipt_weight": rcpt_models[best_rcpt_layer][0],
            "receipt_bias": rcpt_models[best_rcpt_layer][1],
            "summary": summary,
        },
        out_dir / "dual_gate_bundle.pt",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 Dual-Gate Probe v2 on ContextPollute-Bench")
    ap.add_argument("--data", type=Path, required=True, help="ContextPollute train.jsonl (preferred) or val.jsonl")
    ap.add_argument("--model", type=str, required=True, help="Local HF model path")
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 12, 16, 20, 24, 28, 32])
    ap.add_argument("--receipt-feature-mode", choices=["domain_invariant", "full_4d"], default="domain_invariant")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-samples", type=int, default=1500, help="0 = use all rows")
    ap.add_argument("--max-length", type=int, default=6144)
    ap.add_argument("--l2-reg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--local-files-only", action="store_true", default=True)
    args = ap.parse_args()
    run_probe(args)


if __name__ == "__main__":
    main()
