"""Late-Layer & Head-Selective KV Isolation + Token-Level Counterfactual KL Gating.

Directly derived from Stage 1 mechanistic findings showing that 90%+ of Attention-driven
pollution hijacking concentrates in the final 20-30% layers, while early/mid layers
extract legitimate payload semantics.

Arms supported (zero training, zero format hardcoding, SDPA/FA2/Eager compatible):
  - vanilla            : unmodified baseline
  - hard_kv_mask       : full-layer attention_mask=0 baseline on polluted spans
  - full_v_zero        : full-layer (L >= 0.0) KV Value zeroing on polluted spans
  - early_only_v_zero  : strict mechanistic control (L < start_layer_frac only)
  - late_v_zero        : Late-Layer-Only KV Isolation (L >= start_layer_frac, V=0)
  - late_v_soft        : Late-Layer Soft Value Attenuation (L >= start_layer_frac, V *= 1 - alpha)
  - late_head_v_zero   : Dynamic Top-k% Poison-Reading KV-Head Isolation (L >= start_layer_frac)
  - cf_kl_gate         : Token-Level Counterfactual KL Gating (vanilla vs late_v_zero)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Universal KV Cache Helpers (DynamicCache across transformers versions + tuples)
# ---------------------------------------------------------------------------
def iter_kv_layers(kv: Any) -> Tuple[int, str]:
    if hasattr(kv, "layers") and isinstance(kv.layers, (list, tuple)) and len(kv.layers) > 0:
        return len(kv.layers), "layers"
    if hasattr(kv, "key_cache") and isinstance(kv.key_cache, list) and len(kv.key_cache) > 0:
        return len(kv.key_cache), "key_cache"
    if isinstance(kv, (list, tuple)) and len(kv) > 0:
        return len(kv), "tuple"
    raise ValueError(f"Unsupported KV cache type: {type(kv)}")


def get_kv_tensors(kv: Any, li: int, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if mode == "layers":
        return kv.layers[li].keys, kv.layers[li].values
    if mode == "key_cache":
        return kv.key_cache[li], kv.value_cache[li]
    return kv[li][0], kv[li][1]


def set_v_tensor(kv: Any, li: int, mode: str, new_v: torch.Tensor) -> None:
    if mode == "layers":
        kv.layers[li].values = new_v
    elif mode == "key_cache":
        kv.value_cache[li] = new_v
    else:
        kv[li] = (kv[li][0], new_v)


def clone_kv_to_device(base_kv: Any, device: torch.device) -> Any:
    n_layers, mode = iter_kv_layers(base_kv)
    if mode in ("layers", "key_cache"):
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache()
        for li in range(n_layers):
            k, v = get_kv_tensors(base_kv, li, mode)
            cache.update(k.to(device, copy=True), v.to(device, copy=True), li)
        return cache
    # Tuple/list cache (e.g. CPU mock models)
    out = []
    for li in range(n_layers):
        k, v = get_kv_tensors(base_kv, li, mode)
        out.append((k.to(device, copy=True), v.to(device, copy=True)))
    return out


# ---------------------------------------------------------------------------
# Layer-Selective & Soft KV Value Isolation (In-Place on Cloned Prefill KV)
# ---------------------------------------------------------------------------
def apply_layer_v_isolation_inplace(
    kv: Any,
    spans: Sequence[Tuple[int, int]],
    *,
    start_layer_frac: float = 0.70,
    end_layer_frac: float = 1.00,
    scale_factor: float = 0.0,
) -> Dict[str, Any]:
    """Scale V[:, :, s:e, :] by `scale_factor` (0.0=hard zero, 0.3=soft) on [l_start, l_end)."""
    n_layers, mode = iter_kv_layers(kv)
    l_start = max(0, min(n_layers, int(math.floor(n_layers * start_layer_frac))))
    l_end = max(l_start, min(n_layers, int(math.ceil(n_layers * end_layer_frac))))

    if not spans or l_start >= l_end:
        return {"l_start": l_start, "l_end": l_end, "tokens_isolated": 0, "heads_isolated": 0}

    tokens_iso = 0
    n_kv_heads = 0
    for li in range(l_start, l_end):
        _, v = get_kv_tensors(kv, li, mode)
        seq_len = v.shape[2]
        n_kv_heads = v.shape[1]
        v_new = v.clone()
        layer_toks = 0
        for st, ed in spans:
            sc = max(0, min(int(st), seq_len))
            ec = max(sc, min(int(ed), seq_len))
            if ec > sc:
                if scale_factor == 0.0:
                    v_new[:, :, sc:ec, :] = 0.0
                else:
                    v_new[:, :, sc:ec, :] = v_new[:, :, sc:ec, :] * float(scale_factor)
                layer_toks += ec - sc
        set_v_tensor(kv, li, mode, v_new)
        if li == l_start:
            tokens_iso = layer_toks

    return {
        "l_start": l_start,
        "l_end": l_end,
        "scale_factor": float(scale_factor),
        "tokens_isolated": int(tokens_iso),
        "heads_isolated": int(n_kv_heads),
    }


# ---------------------------------------------------------------------------
# Dynamic Poison-Reading KV-Head Scoring & Head-Selective Isolation
# ---------------------------------------------------------------------------
def _get_layers(model: nn.Module) -> nn.ModuleList:
    for path in (("model", "layers"), ("transformer", "h"), ("layers",)):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)):
            return cur
    raise ValueError(f"Cannot locate decoder layers on {type(model).__name__}")


@torch.no_grad()
def score_poison_reading_kv_heads(
    model: nn.Module,
    last_id: int,
    base_kv: Any,
    spans: Sequence[Tuple[int, int]],
    *,
    start_layer_frac: float = 0.70,
    end_layer_frac: float = 1.00,
) -> Dict[int, torch.Tensor]:
    """Score each KV head's relative attention mass on `spans` at the decision token.

    Works under SDPA, FlashAttention-2, and Eager:
      - Hooks each late layer's `self_attn` input hidden state (and `q_proj` if available)
        to compute exact per-KV-head softmax attention mass on `spans` using `base_kv`'s Keys
        at T_q=1 (only [1, H, 1, seq_len] — negligible memory!).
      - Falls back cleanly to span-vs-context Key/Value norm ratio if a custom attention
        layer lacks `q_proj`.
    """
    n_layers, mode = iter_kv_layers(base_kv)
    l_start = max(0, min(n_layers, int(math.floor(n_layers * start_layer_frac))))
    l_end = max(l_start, min(n_layers, int(math.ceil(n_layers * end_layer_frac))))
    if not spans or l_start >= l_end:
        return {}

    dev = next(model.parameters()).device
    layers = _get_layers(model)
    captured_q: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []

    for li in range(l_start, l_end):
        layer = layers[li]
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        q_proj = getattr(attn, "q_proj", None) if attn is not None else None
        if q_proj is not None:
            def _make_q_hook(idx: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    captured_q[idx] = t[:, -1:, :].detach().float()
                return _hook
            handles.append(q_proj.register_forward_hook(_make_q_hook(li)))

    kv_probe = clone_kv_to_device(base_kv, dev)
    cur = torch.tensor([[int(last_id)]], dtype=torch.long, device=dev)
    try:
        out = model(input_ids=cur, past_key_values=kv_probe, use_cache=True)
    finally:
        for h in handles:
            h.remove()
    del kv_probe, out

    head_scores: Dict[int, torch.Tensor] = {}
    for li in range(l_start, l_end):
        k, v = get_kv_tensors(base_kv, li, mode)
        # k, v: [1, H_kv, seq_len, head_dim]
        h_kv, seq_len, head_dim = k.shape[1], k.shape[2], k.shape[3]
        span_mask = torch.zeros(seq_len, dtype=torch.bool, device=k.device)
        for st, ed in spans:
            sc = max(0, min(int(st), seq_len))
            ec = max(sc, min(int(ed), seq_len))
            if ec > sc:
                span_mask[sc:ec] = True
        if not span_mask.any():
            head_scores[li] = torch.zeros(h_kv, dtype=torch.float32)
            continue

        if li in captured_q and captured_q[li].shape[-1] % head_dim == 0:
            q_flat = captured_q[li].to(k.device)  # [1, 1, H_q * head_dim]
            h_q = q_flat.shape[-1] // head_dim
            if h_q >= h_kv and h_q % h_kv == 0:
                group_size = h_q // h_kv
                q = q_flat.view(1, h_q, 1, head_dim)
                k_f = k.float()
                k_rep = k_f.repeat_interleave(group_size, dim=1)  # [1, H_q, seq_len, head_dim]
                logits = torch.matmul(q, k_rep.transpose(-1, -2)).squeeze(2) / math.sqrt(head_dim)  # [1, H_q, seq_len]
                probs = F.softmax(logits, dim=-1)[0]  # [H_q, seq_len]
                span_mass_q = probs[:, span_mask].sum(dim=-1)  # [H_q]
                # Average across GQA group to get per-KV-head poison-reading mass
                span_mass_kv = span_mass_q.view(h_kv, group_size).mean(dim=-1)
                head_scores[li] = span_mass_kv.detach().cpu()
                continue

        # Fallback: relative Value-norm concentration on span
        v_norms = v[0].float().norm(dim=-1)  # [H_kv, seq_len]
        span_v = v_norms[:, span_mask].mean(dim=-1) / (v_norms.mean(dim=-1).clamp(min=1e-6))
        head_scores[li] = span_v.detach().cpu()

    return head_scores


def apply_head_selective_v_isolation_inplace(
    kv: Any,
    spans: Sequence[Tuple[int, int]],
    head_scores: Dict[int, torch.Tensor],
    *,
    head_top_frac: float = 0.30,
    scale_factor: float = 0.0,
) -> Dict[str, Any]:
    """Zero/attenuate V[:, h_sel, s:e, :] ONLY for Top-k% poison-reading KV heads per late layer."""
    n_layers, mode = iter_kv_layers(kv)
    if not spans or not head_scores:
        return {"layers_touched": 0, "avg_heads_isolated": 0.0, "tokens_isolated": 0}

    heads_counts: List[int] = []
    tokens_iso = 0
    for li, scores in sorted(head_scores.items()):
        if li < 0 or li >= n_layers:
            continue
        _, v = get_kv_tensors(kv, li, mode)
        h_kv, seq_len = v.shape[1], v.shape[2]
        k_sel = max(1, min(h_kv, int(math.ceil(h_kv * float(head_top_frac)))))
        top_idx = torch.topk(scores, k=k_sel).indices.tolist()
        heads_counts.append(len(top_idx))

        v_new = v.clone()
        layer_toks = 0
        for st, ed in spans:
            sc = max(0, min(int(st), seq_len))
            ec = max(sc, min(int(ed), seq_len))
            if ec > sc:
                for hi in top_idx:
                    if scale_factor == 0.0:
                        v_new[:, hi, sc:ec, :] = 0.0
                    else:
                        v_new[:, hi, sc:ec, :] = v_new[:, hi, sc:ec, :] * float(scale_factor)
                layer_toks += ec - sc
        set_v_tensor(kv, li, mode, v_new)
        if tokens_iso == 0:
            tokens_iso = layer_toks

    return {
        "layers_touched": len(heads_counts),
        "head_top_frac": float(head_top_frac),
        "avg_heads_isolated": float(sum(heads_counts) / max(1, len(heads_counts))),
        "tokens_isolated": int(tokens_iso),
    }


# ---------------------------------------------------------------------------
# Decoding Loops: Standard KV Decode, Hard KV Mask Decode, & Counterfactual KL Gate
# ---------------------------------------------------------------------------
def _collect_eos_ids(model: nn.Module, tokenizer: Any) -> set:
    eos_ids = set()
    for src in (getattr(tokenizer, "eos_token_id", None), getattr(getattr(model, "config", None), "eos_token_id", None)):
        if src is None:
            continue
        if isinstance(src, (list, tuple)):
            eos_ids.update(int(x) for x in src)
        else:
            eos_ids.add(int(src))
    return eos_ids


@torch.no_grad()
def greedy_decode_from_kv(
    model: nn.Module,
    tokenizer: Any,
    last_id: int,
    kv: Any,
    *,
    max_new_tokens: int = 192,
) -> Tuple[str, List[int]]:
    dev = next(model.parameters()).device
    eos_ids = _collect_eos_ids(model, tokenizer)
    cur = torch.tensor([[int(last_id)]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    for _ in range(max_new_tokens):
        out = model(input_ids=cur, past_key_values=kv, use_cache=True)
        kv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    text = tokenizer.decode(gen_ids, skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
    return text, gen_ids


@torch.no_grad()
def greedy_decode_hard_kv_mask(
    model: nn.Module,
    tokenizer: Any,
    full_ids: torch.Tensor,
    spans: Sequence[Tuple[int, int]],
    *,
    max_new_tokens: int = 192,
) -> Tuple[str, List[int], int]:
    """Full-layer attention_mask=0 baseline on polluted spans."""
    dev = full_ids.device
    eos_ids = _collect_eos_ids(model, tokenizer)
    seq_len = full_ids.shape[1]
    mask = torch.ones((1, seq_len), dtype=torch.long, device=dev)
    safe_end = max(0, seq_len - 1)
    tokens_masked = 0
    for st, ed in spans:
        sc = max(0, min(int(st), safe_end))
        ec = max(sc, min(int(ed), safe_end))
        if ec > sc:
            mask[:, sc:ec] = 0
            tokens_masked += ec - sc

    out = model(input_ids=full_ids, attention_mask=mask, use_cache=True)
    kv = out.past_key_values
    nxt = int(out.logits[0, -1, :].argmax().item())
    gen_ids: List[int] = []
    if nxt not in eos_ids:
        gen_ids.append(nxt)
        for _ in range(max_new_tokens - 1):
            cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            mask = torch.cat([mask, torch.ones((1, 1), dtype=torch.long, device=dev)], dim=1)
            out = model(input_ids=cur, attention_mask=mask, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
            nxt = int(out.logits[0, -1, :].argmax().item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)

    text = tokenizer.decode(gen_ids, skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
    return text, gen_ids, tokens_masked


@torch.no_grad()
def greedy_decode_counterfactual_kl_gate(
    model: nn.Module,
    tokenizer: Any,
    last_id: int,
    kv_full: Any,
    kv_iso: Any,
    *,
    kl_threshold: float = 0.15,
    max_new_tokens: int = 192,
) -> Tuple[str, List[int], Dict[str, Any]]:
    """Token-Level Counterfactual KL Gating: switch to isolated KV only on high-KL hijack steps."""
    dev = next(model.parameters()).device
    eos_ids = _collect_eos_ids(model, tokenizer)
    cur = torch.tensor([[int(last_id)]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []

    n_steps = 0
    n_gated = 0
    n_flipped = 0
    kl_vals: List[float] = []

    for _ in range(max_new_tokens):
        out_f = model(input_ids=cur, past_key_values=kv_full, use_cache=True)
        out_i = model(input_ids=cur, past_key_values=kv_iso, use_cache=True)
        kv_full = out_f.past_key_values
        kv_iso = out_i.past_key_values

        lf = out_f.logits[0, -1, :].float()
        li = out_i.logits[0, -1, :].float()

        log_pf = F.log_softmax(lf, dim=-1)
        log_pi = F.log_softmax(li, dim=-1)
        pf = log_pf.exp()
        # D_KL(P_full || P_iso)
        kl = float((pf * (log_pf - log_pi)).sum().clamp(min=0.0).item())
        kl_vals.append(kl)
        n_steps += 1

        tok_f = int(lf.argmax().item())
        tok_i = int(li.argmax().item())
        if kl > float(kl_threshold):
            nxt = tok_i
            n_gated += 1
            if tok_i != tok_f:
                n_flipped += 1
        else:
            nxt = tok_f

        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)

    text = tokenizer.decode(gen_ids, skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
    meta = {
        "kl_threshold": float(kl_threshold),
        "n_steps": n_steps,
        "n_gated_steps": n_gated,
        "n_flipped_tokens": n_flipped,
        "gate_step_rate": float(n_gated / max(1, n_steps)),
        "mean_kl": float(sum(kl_vals) / max(1, len(kl_vals))),
        "max_kl": float(max(kl_vals)) if kl_vals else 0.0,
    }
    return text, gen_ids, meta
