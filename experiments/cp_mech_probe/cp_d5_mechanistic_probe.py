#!/usr/bin/env python3
"""Deep Mechanistic Probe of D3+D5 RoPE Aging on ContextPollute OOD-600.

Unpacks WHY Isometric RoPE Aging (D5, -4096) beats Delete-and-Shift (+2.83 pp, 30W/13L)
and WHY it still misses the remaining ~16% errors (66% of which have dec_ok=True, i.e.,
wrong tool/entity-copy failures!).

Measures 3 exact white-box mechanisms on frozen D3 atomic spans (and GT spans):
  Part 1: D3 Span Coverage vs GT Polluted Spans (full hit / partial hit / miss / over-flagging)
  Part 2: Exact Post-QK-Norm, Post-RoPE Spectral Decomposition of Q·K on Polluted Spans:
          - Attention mass on polluted spans across Early (0-25%), Mid (25-70%), Late (70-100%)
          - Frequency-band Q·K dot product decomposition (High / Mid / Low 1/3 dims)
            BEFORE vs AFTER D5 (-4096), proving whether Low-Freq semantic dims leak copy signals!
  Part 3: Exact Attention & MLP Logit-Lens Cascade (LateNegA, LateNegM, ExtA%, ExtM%)
          + 1-Step Net Utility (Wins on Flipped vs Losses on Survived) across 9 Isometric/KV operators:
            1. vanilla
            2. delete_and_shift (physical KV deletion + RoPE left-shift)
            3. d5_rope4096      (current v10 champion: R(-4096 * p) on L >= 15%)
            4. d5_high_mid_only (rotate ONLY High+Mid freq [0:2/3], freeze Low freq [2/3:1])
            5. d5_low_only_pi   (rotate ONLY Low freq [2/3:1] by pi*p — pure test of Low-Freq hijack!)
            6. d5_orth_90       (exact pi/2 orthogonal rotation across ALL freq dims — rope_theta-free!)
            7. d5_antipodal_pi  (exact pi antipodal inversion K -> -K across ALL freq dims!)
            8. d5_4096_vdamp    (D5 -4096 + late-band V *= 0.2 on L >= 50%)
            9. d5_suffix_repair (D5 -4096 + re-prefill suffix tokens after polluted span to wipe prefill leakage!)
"""
from __future__ import annotations

import argparse
import difflib
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ_ROOT = Path(__file__).resolve().parents[2]
for sub in (
    "experiments/contextpollute_dual_gate_v3",
    "experiments/contextpollute_aligned_baselines",
    "experiments/contextpollute_v9_d3_rope",
    "experiments/contextpollute_v10_aligned_and_cross",
    "experiments/attn_mlp_method_dev",
):
    p = str((PROJ_ROOT / sub).resolve())
    if p not in sys.path:
        sys.path.insert(0, p)

from run_contextpollute_dual_gate_probe import (
    compute_message_token_spans,
    get_decoder_layers,
    get_pre_mlp_module,
)
from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache
from aligned_baselines import apply_delete_and_shift_inplace, get_rope_theta
from d3_rope_unified import (
    apply_d5_rope_time_shift_inplace,
    get_k_tensor,
    get_v_tensor,
    iter_kv_layers,
    load_d3_gate_bundle,
    score_units_d3,
    select_d3_units,
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _free_kv(kv: Any) -> None:
    if kv is not None:
        if hasattr(kv, "layers"):
            for ly in kv.layers:
                ly.keys = None
                ly.values = None
        elif hasattr(kv, "key_cache"):
            kv.key_cache.clear()
            kv.value_cache.clear()
    del kv


def _get_lm_head_weight(model: nn.Module) -> torch.Tensor:
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        return model.lm_head.weight
    return model.get_output_embeddings().weight


def _msg_sig(msg: Dict[str, Any]) -> str:
    role = str(msg.get("role", ""))
    c = msg.get("content", "")
    if not isinstance(c, str):
        c = json.dumps(c, ensure_ascii=False, sort_keys=True)
    tc = msg.get("tool_calls")
    tc_s = json.dumps(tc, ensure_ascii=False, sort_keys=True) if tc else ""
    return f"{role}|{c.strip()}|{tc_s}"


def get_gt_polluted_spans(
    clean_msgs: Sequence[Dict[str, Any]],
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
) -> List[Tuple[int, int]]:
    sm = difflib.SequenceMatcher(None, [_msg_sig(m) for m in clean_msgs], [_msg_sig(m) for m in poll_msgs])
    idxs = []
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            idxs.extend(range(j1, j2))
    idxs = sorted(set(idxs))
    spans = []
    for i in idxs:
        if i < len(msg_spans):
            s = max(0, min(int(msg_spans[i][0]), prefix_len))
            e = max(s, min(int(msg_spans[i][1]), prefix_len))
            if e > s:
                spans.append((s, e))
    return spans


def _span_iou_and_recall(
    pred_spans: Sequence[Tuple[int, int]],
    gt_spans: Sequence[Tuple[int, int]],
    seq_len: int,
) -> Tuple[float, float, float]:
    p_m = np.zeros(seq_len, dtype=bool)
    g_m = np.zeros(seq_len, dtype=bool)
    for s, e in pred_spans:
        p_m[max(0, s):min(seq_len, e)] = True
    for s, e in gt_spans:
        g_m[max(0, s):min(seq_len, e)] = True
    inter = int((p_m & g_m).sum())
    union = int((p_m | g_m).sum())
    p_sum = int(p_m.sum())
    g_sum = int(g_m.sum())
    iou = inter / max(1, union)
    rec = inter / max(1, g_sum)
    prec = inter / max(1, p_sum) if p_sum > 0 else 0.0
    return iou, rec, prec


# ---------------------------------------------------------------------------
# Spectral & Isometric KV Operators (All Drop-In Replacements for D5!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def apply_spectral_rope_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    mode_name: str,
    delta_pos: float = -4096.0,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
) -> None:
    """Applies frequency-selective or uniform-angle isometric rotation to K_P.
    Note on HuggingFace RoPE layout:
      x_rot = x * cos(cat([ang, ang])) + rotate_half(x) * sin(cat([ang, ang]))
      where ang[j] (j = 0..half-1) corresponds to frequency pair (j, j + half):
        - High-freq: j in [0, half//3)
        - Mid-freq : j in [half//3, 2*half//3)
        - Low-freq : j in [2*half//3, half)
    """
    if not polluted_spans:
        return
    n_layers, kv_mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(past_key_values, start_layer, kv_mode).shape[-1]
    half = head_dim // 2
    b1 = half // 3
    b2 = (2 * half) // 3
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))

    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, kv_mode)
        vt = get_v_tensor(past_key_values, li, kv_mode)
        seq_len = kt.shape[2]
        freqs_dev = inv_freq.to(device=kt.device)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s >= e:
                continue
            p = float(prob)
            if mode_name == "d5_high_mid_only":
                angles = (float(delta_pos) * p) * freqs_dev.clone()
                angles[b2:] = 0.0  # Freeze Low-freq semantic dims!
            elif mode_name == "d5_low_only_pi":
                angles = torch.zeros_like(freqs_dev)
                angles[b2:] = math.pi * p  # Rotate ONLY Low-freq semantic dims by pi!
            elif mode_name == "d5_orth_90":
                angles = torch.full_like(freqs_dev, (math.pi / 2.0) * p)
            elif mode_name == "d5_antipodal_pi":
                angles = torch.full_like(freqs_dev, math.pi * p)
            elif mode_name == "d5_rope16384":
                angles = (-16384.0 * p) * freqs_dev
            elif mode_name == "d5_hybrid_low_pi":
                # Standard -4096 on High+Mid + exact pi inversion on Low-freq semantic dims!
                angles = (float(delta_pos) * p) * freqs_dev.clone()
                angles[b2:] = math.pi * p
            elif mode_name == "d5_4096_vdamp":
                angles = (float(delta_pos) * p) * freqs_dev
            else:
                raise ValueError(f"Unknown spectral mode: {mode_name}")

            emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
            cos_v, sin_v = torch.cos(emb), torch.sin(emb)
            k_seg = kt[:, :, s:e, :].float()
            k_rot = k_seg * cos_v + _rotate_half(k_seg) * sin_v
            kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))

            if mode_name == "d5_4096_vdamp" and li >= int(n_layers * 0.50):
                vt[:, :, s:e, :].mul_(1.0 - 0.80 * p)


@torch.no_grad()
def build_d5_suffix_repaired_kv(
    model: nn.Module,
    prefix_ids: List[int],
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = -4096.0,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    max_suffix_len: int = 256,
) -> Any:
    """Applies D5 RoPE Aging to polluted spans, THEN re-prefills ONLY the suffix tokens
    after the last polluted span so post-pollution residual/KV leakage is wiped clean!
    """
    dev = model.device
    if not polluted_spans:
        inp = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
        return model(input_ids=inp, use_cache=True).past_key_values

    last_end = max(int(e) for (_, e), _ in polluted_spans)
    prefix_len = len(prefix_ids)
    # Keep cut at last_end (capped to max_suffix_len from end for speed)
    cut = max(last_end, prefix_len - max_suffix_len)
    if cut >= prefix_len:
        # No suffix tokens after last_end -> same as standard D5
        inp = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
        kv = model(input_ids=inp, use_cache=True).past_key_values
        apply_d5_rope_time_shift_inplace(
            kv, polluted_spans, delta_pos=delta_pos, rope_theta=rope_theta, start_layer_frac=start_layer_frac
        )
        return kv

    head_t = torch.tensor([prefix_ids[:cut]], dtype=torch.long, device=dev)
    kv = model(input_ids=head_t, use_cache=True).past_key_values
    # Age polluted spans in the prefix BEFORE computing the suffix!
    apply_d5_rope_time_shift_inplace(
        kv, polluted_spans, delta_pos=delta_pos, rope_theta=rope_theta, start_layer_frac=start_layer_frac
    )
    tail_t = torch.tensor([prefix_ids[cut:]], dtype=torch.long, device=dev)
    kv = model(input_ids=tail_t, past_key_values=kv, use_cache=True).past_key_values
    return kv


# ---------------------------------------------------------------------------
# Exact Post-QK-Norm + Post-RoPE Spectral & Attention Mass Extractor (T_q=1)
# ---------------------------------------------------------------------------
@torch.no_grad()
def measure_spectral_qk_and_attn(
    model: nn.Module,
    last_id: int,
    kv_cache: Any,
    span_mask_np: np.ndarray,
) -> Dict[str, Any]:
    """Single T_q=1 forward pass extracting EXACT post-QK-Norm, post-RoPE query_states
    and computing:
      - Per-layer mean attention mass on span_mask_np
      - Per-layer mean Q·K logit contribution on span_mask_np split by RoPE freq band:
        High [0:half//3), Mid [half//3:2*half//3), Low [2*half//3:half)
    """
    dev = model.device
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    captured_q_rot: Dict[int, torch.Tensor] = {}
    handles = []

    for li, layer in enumerate(layers):
        attn = layer.self_attn

        def _mk_pre(idx: int, mod: nn.Module):
            def _pre(_m, args, kwargs):
                hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                pos_emb = kwargs.get("position_embeddings", None)
                if hs is None or pos_emb is None:
                    return
                q = mod.q_proj(hs[:, -1:, :]).view(1, 1, -1, mod.head_dim)
                if hasattr(mod, "q_norm") and mod.q_norm is not None:
                    q = mod.q_norm(q)
                q = q.transpose(1, 2)  # [1, H_q, 1, hd]
                cos, sin = pos_emb
                c_l = cos[:, -1:, :].unsqueeze(1)
                s_l = sin[:, -1:, :].unsqueeze(1)
                q_rot = (q * c_l) + (_rotate_half(q) * s_l)
                captured_q_rot[idx] = q_rot.detach().float()
            return _pre

        handles.append(attn.register_forward_pre_hook(_mk_pre(li, attn), with_kwargs=True))

    kv_clone = clone_kv_cache(kv_cache)
    try:
        _ = model(input_ids=torch.tensor([[int(last_id)]], dtype=torch.long, device=dev), past_key_values=kv_clone, use_cache=True)
    finally:
        for h in handles:
            h.remove()
        _free_kv(kv_clone)

    _, kv_mode = iter_kv_layers(kv_cache)
    span_t = torch.tensor(span_mask_np, dtype=torch.bool, device=dev)

    attn_mass = np.zeros(n_layers, dtype=np.float64)
    qk_high = np.zeros(n_layers, dtype=np.float64)
    qk_mid = np.zeros(n_layers, dtype=np.float64)
    qk_low = np.zeros(n_layers, dtype=np.float64)

    for li in range(n_layers):
        attn = layers[li].self_attn
        k = get_k_tensor(kv_cache, li, kv_mode)  # [1, H_kv, S, hd]
        h_kv, S, hd = k.shape[1], k.shape[2], k.shape[3]
        half = hd // 2
        b1, b2 = half // 3, (2 * half) // 3
        q_rot = captured_q_rot[li].to(k.device)  # [1, H_q, 1, hd]
        h_q = q_rot.shape[1]
        g = h_q // h_kv
        k_rep = k.float().repeat_interleave(g, dim=1)  # [1, H_q, S, hd]
        scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(hd)))

        logits = torch.matmul(q_rot, k_rep.transpose(-1, -2)).squeeze(2) * scaling  # [1, H_q, S]
        probs = F.softmax(logits, dim=-1)[0]  # [H_q, S]
        sm = span_t[:S]
        if sm.any():
            attn_mass[li] = float(probs[:, sm].sum(dim=-1).mean().item())
            # Spectral decomposition of q_rot * k_rep on span tokens (paired dims j and j+half)
            # q_rot: [1, H_q, 1, hd], k_span: [1, H_q, M, hd]
            k_span = k_rep[:, :, sm, :]
            prod = (q_rot * k_span) * scaling  # [1, H_q, M, hd]
            # Pair energies: prod[..., j] + prod[..., j + half]
            pair_dot = prod[..., :half] + prod[..., half:]  # [1, H_q, M, half]
            qk_high[li] = float(pair_dot[..., :b1].sum(dim=-1).mean().item())
            qk_mid[li] = float(pair_dot[..., b1:b2].sum(dim=-1).mean().item())
            qk_low[li] = float(pair_dot[..., b2:].sum(dim=-1).mean().item())

    del captured_q_rot
    return {
        "attn_mass": attn_mass,
        "qk_high": qk_high,
        "qk_mid": qk_mid,
        "qk_low": qk_low,
    }


class LastTokenAttnMLPProbe:
    def __init__(self, model: nn.Module) -> None:
        self.layers = get_decoder_layers(model)
        self.n_layers = len(self.layers)
        self._handles: List[Any] = []
        self.attn_w: Dict[int, torch.Tensor] = {}
        self.mlp_w: Dict[int, torch.Tensor] = {}

    def __enter__(self) -> "LastTokenAttnMLPProbe":
        self.attn_w.clear()
        self.mlp_w.clear()
        for li, layer in enumerate(self.layers):
            def _ha(idx: int):
                def _fn(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    self.attn_w[idx] = t[0, -1, :].detach().float().cpu()
                return _fn
            def _hm(idx: int):
                def _fn(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    self.mlp_w[idx] = t[0, -1, :].detach().float().cpu()
                return _fn
            self._handles.append(layer.self_attn.register_forward_hook(_ha(li)))
            self._handles.append(layer.mlp.register_forward_hook(_hm(li)))
        return self

    def __exit__(self, *args: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def project(self, d_vec: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        a = np.zeros(self.n_layers, dtype=np.float64)
        m = np.zeros(self.n_layers, dtype=np.float64)
        d = d_vec.detach().float().cpu()
        for li in range(self.n_layers):
            if li in self.attn_w:
                a[li] = float(torch.dot(self.attn_w[li], d).item())
            if li in self.mlp_w:
                m[li] = float(torch.dot(self.mlp_w[li], d).item())
        return a, m


@torch.no_grad()
def find_first_divergence(
    model: nn.Module,
    c_ids: List[int],
    p_ids: List[int],
    max_steps: int = 32,
) -> Tuple[List[int], int, int, bool]:
    dev = model.device
    out_c = model(input_ids=torch.tensor([c_ids], dtype=torch.long, device=dev), use_cache=True)
    out_p = model(input_ids=torch.tensor([p_ids], dtype=torch.long, device=dev), use_cache=True)
    kvc, kvp = out_c.past_key_values, out_p.past_key_values
    yc = int(out_c.logits[0, -1].argmax().item())
    yp = int(out_p.logits[0, -1].argmax().item())
    if yc != yp:
        _free_kv(kvc)
        _free_kv(kvp)
        return [], yc, yp, True
    shared = [yc]
    for _ in range(max_steps - 1):
        nxt = torch.tensor([[yc]], dtype=torch.long, device=dev)
        out_c = model(input_ids=nxt, past_key_values=kvc, use_cache=True)
        out_p = model(input_ids=nxt, past_key_values=kvp, use_cache=True)
        kvc, kvp = out_c.past_key_values, out_p.past_key_values
        yc = int(out_c.logits[0, -1].argmax().item())
        yp = int(out_p.logits[0, -1].argmax().item())
        if yc != yp:
            _free_kv(kvc)
            _free_kv(kvp)
            return shared, yc, yp, True
        shared.append(yc)
    _free_kv(kvc)
    _free_kv(kvp)
    return [], shared[0], shared[0], False


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Deep Mechanistic Probe of D3+D5 RoPE Aging on ContextPollute OOD-600")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--d3-ckpt", type=str, required=True)
    ap.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--d3-threshold", type=float, default=0.50)
    ap.add_argument("--max-samples", type=int, default=250)
    ap.add_argument("--max-length", type=int, default=8192)
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    d3_bundle = load_d3_gate_bundle(args.d3_ckpt)
    d3_rcpt_layers = [int(x) for x in d3_bundle["rcpt_layers"]]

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
    dev = model.device
    dec_layers = get_decoder_layers(model)
    n_layers = len(dec_layers)
    l_25 = int(math.floor(n_layers * 0.25))
    l_70 = int(math.floor(n_layers * 0.70))
    rope_theta = get_rope_theta(model)
    w_u = _get_lm_head_weight(model)

    # Register D3 receipt pre-MLP hooks
    probe_buf: Dict[int, torch.Tensor] = {}
    cap_probe = [False]
    d3_handles = []
    for li in d3_rcpt_layers:
        mod = get_pre_mlp_module(dec_layers[li])
        def _mk(idx: int):
            def _h(_m, inp):
                if cap_probe[0] and inp:
                    probe_buf[idx] = inp[0][0].detach().to(torch.float32).cpu()
            return _h
        d3_handles.append(mod.register_forward_pre_hook(_mk(li)))

    rows = [json.loads(l) for l in Path(args.data).open(encoding="utf-8") if l.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    # Accumulators
    d3_ious, d3_recs, d3_precs = [], [], []
    spec_van_mass, spec_d5_mass = [], []
    spec_van_qk = {"high": [], "mid": [], "low": []}
    spec_d5_qk = {"high": [], "mid": [], "low": []}

    op_names = (
        "delete_and_shift",
        "d5_rope4096",
        "d5_rope16384",
        "d5_high_mid_only",
        "d5_low_only_pi",
        "d5_hybrid_low_pi",
        "d5_orth_90",
        "d5_antipodal_pi",
        "d5_4096_vdamp",
        "d5_suffix_repair",
        "d5_low_pi_suffix",
    )
    cascade_dA: Dict[str, List[np.ndarray]] = {"van": []}
    cascade_dM: Dict[str, List[np.ndarray]] = {"van": []}
    wins: Dict[str, int] = {k: 0 for k in op_names}
    losses: Dict[str, int] = {k: 0 for k in op_names}
    for k in op_names:
        cascade_dA[k] = []
        cascade_dM[k] = []

    n_flipped = 0
    n_survived = 0
    t0 = time.time()

    try:
        for idx, row in enumerate(rows):
            clean_msgs = row["original_context"]
            poll_msgs = row["polluted_context"]
            tools = row.get("current_tools") or row.get("tools") or None

            c_ids, _ = compute_message_token_spans(tok, clean_msgs, tools, max_length=args.max_length)
            p_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
            if len(p_ids) < 12 or len(c_ids) < 12:
                continue

            prefix_ids, last_id = p_ids[:-1], p_ids[-1]
            prefix_len = len(prefix_ids)

            # 1) Prefill polluted prefix and score D3 atomic spans (exact v10 protocol!)
            probe_buf.clear()
            cap_probe[0] = True
            with torch.no_grad():
                pref_out = model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=True)
            cap_probe[0] = False
            base_kv = pref_out.past_key_values
            del pref_out

            rcpt_list = [probe_buf[li] for li in d3_rcpt_layers]
            scored_units = score_units_d3(poll_msgs, msg_spans, prefix_len, rcpt_list, d3_bundle["full_gate"], build_atomic_tool_turns)
            d3_spans = select_d3_units(scored_units, threshold=args.d3_threshold)
            probe_buf.clear()

            gt_spans = get_gt_polluted_spans(clean_msgs, poll_msgs, msg_spans, prefix_len)
            if gt_spans:
                iou, rec, prec = _span_iou_and_recall([sp for sp, _ in d3_spans], gt_spans, prefix_len)
                d3_ious.append(iou)
                d3_recs.append(rec)
                d3_precs.append(prec)

            if not d3_spans:
                _free_kv(base_kv)
                continue

            # 2) Part 2: Spectral & Attention Mass BEFORE vs AFTER D5 (-4096) on D3 spans
            span_mask = np.zeros(prefix_len, dtype=bool)
            for (ts, te), _ in d3_spans:
                span_mask[max(0, ts):min(prefix_len, te)] = True
            if span_mask.any():
                sv = measure_spectral_qk_and_attn(model, last_id, base_kv, span_mask)
                kv_d5_tmp = clone_kv_cache(base_kv)
                apply_d5_rope_time_shift_inplace(kv_d5_tmp, d3_spans, delta_pos=-4096.0, rope_theta=rope_theta, start_layer_frac=0.15)
                sd = measure_spectral_qk_and_attn(model, last_id, kv_d5_tmp, span_mask)
                _free_kv(kv_d5_tmp)

                spec_van_mass.append(sv["attn_mass"])
                spec_d5_mass.append(sd["attn_mass"])
                for band in ("high", "mid", "low"):
                    spec_van_qk[band].append(sv[f"qk_{band}"])
                    spec_d5_qk[band].append(sd[f"qk_{band}"])

            _free_kv(base_kv)

            # 3) Part 3: Find exact first divergence token (e.g. entity ID / tool name!)
            shared, yc, yp, diverged = find_first_divergence(model, c_ids, p_ids, max_steps=32)
            c_full = c_ids + shared
            p_full = p_ids + shared
            p_pref = p_full[:-1]
            p_last = p_full[-1]

            if diverged:
                n_flipped += 1
            else:
                n_survived += 1

            d_vec = (w_u[yc].detach().float() - w_u[yp].detach().float()).cpu() if diverged else None

            # Prefill p_pref once and clone for all decode-only operators!
            with torch.no_grad():
                p_base_kv = model(input_ids=torch.tensor([p_pref], dtype=torch.long, device=dev), use_cache=True).past_key_values

                # Clean & Vanilla probes (only need probes on flipped!)
                if diverged and d_vec is not None:
                    with LastTokenAttnMLPProbe(model) as pr:
                        _ = model(input_ids=torch.tensor([c_full], dtype=torch.long, device=dev), use_cache=False)
                    ca, cm = pr.project(d_vec)

                    kv_v = clone_kv_cache(p_base_kv)
                    with LastTokenAttnMLPProbe(model) as pr:
                        out_v = model(input_ids=torch.tensor([[p_last]], dtype=torch.long, device=dev), past_key_values=kv_v, use_cache=True)
                    va, vm = pr.project(d_vec)
                    y_van = int(out_v.logits[0, -1].argmax().item())
                    _free_kv(kv_v)
                    cascade_dA["van"].append(va - ca)
                    cascade_dM["van"].append(vm - cm)
                else:
                    kv_v = clone_kv_cache(p_base_kv)
                    y_van = int(model(input_ids=torch.tensor([[p_last]], dtype=torch.long, device=dev), past_key_values=kv_v, use_cache=True).logits[0, -1].argmax().item())
                    _free_kv(kv_v)
                    ca, cm = None, None

                # Evaluate all 8 intervention operators on the EXACT SAME D3 spans!
                for op in op_names:
                    if op == "d5_suffix_repair":
                        kv_op = build_d5_suffix_repaired_kv(
                            model, p_pref, d3_spans, delta_pos=-4096.0, rope_theta=rope_theta, start_layer_frac=0.15
                        )
                    elif op == "d5_low_pi_suffix":
                        # Apply hybrid Low-Freq pi + High/Mid -4096 BEFORE re-prefilling suffix!
                        last_end = max(int(e) for (_, e), _ in d3_spans)
                        cut = max(last_end, len(p_pref) - 256)
                        if cut >= len(p_pref):
                            kv_op = clone_kv_cache(p_base_kv)
                            apply_spectral_rope_inplace(kv_op, d3_spans, mode_name="d5_hybrid_low_pi", delta_pos=-4096.0, rope_theta=rope_theta, start_layer_frac=0.15)
                        else:
                            kv_op = model(input_ids=torch.tensor([p_pref[:cut]], dtype=torch.long, device=dev), use_cache=True).past_key_values
                            apply_spectral_rope_inplace(kv_op, d3_spans, mode_name="d5_hybrid_low_pi", delta_pos=-4096.0, rope_theta=rope_theta, start_layer_frac=0.15)
                            kv_op = model(input_ids=torch.tensor([p_pref[cut:]], dtype=torch.long, device=dev), past_key_values=kv_op, use_cache=True).past_key_values
                    else:
                        kv_op = clone_kv_cache(p_base_kv)
                        if op == "delete_and_shift":
                            apply_delete_and_shift_inplace(kv_op, d3_spans, rope_theta=rope_theta)
                        elif op == "d5_rope4096":
                            apply_d5_rope_time_shift_inplace(kv_op, d3_spans, delta_pos=-4096.0, rope_theta=rope_theta, start_layer_frac=0.15)
                        else:
                            apply_spectral_rope_inplace(kv_op, d3_spans, mode_name=op, delta_pos=-4096.0, rope_theta=rope_theta, start_layer_frac=0.15)

                    # Note: for delete_and_shift, kv_op seq_len shrunk, so cache_position/pos_ids follow kv_op automatically!
                    if diverged and d_vec is not None:
                        with LastTokenAttnMLPProbe(model) as pr:
                            out_op = model(input_ids=torch.tensor([[p_last]], dtype=torch.long, device=dev), past_key_values=kv_op, use_cache=True)
                        oa, om = pr.project(d_vec)
                        cascade_dA[op].append(oa - ca)
                        cascade_dM[op].append(om - cm)
                    else:
                        out_op = model(input_ids=torch.tensor([[p_last]], dtype=torch.long, device=dev), past_key_values=kv_op, use_cache=True)
                    y_op = int(out_op.logits[0, -1].argmax().item())
                    _free_kv(kv_op)

                    if diverged and (y_op == yc):
                        wins[op] += 1
                    elif (not diverged) and (y_van == yc) and (y_op != yc):
                        losses[op] += 1

                _free_kv(p_base_kv)

            if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
                gc.collect()
                torch.cuda.empty_cache()
                print(f"  [CP-Mech] {idx+1}/{len(rows)} | flip={n_flipped} surv={n_survived} | elapsed={time.time()-t0:.1f}s", flush=True)

    finally:
        for h in d3_handles:
            h.remove()

    # --- Summarize & Print ---
    print("\n" + "=" * 106)
    print(f"CONTEXTPOLLUTE D5 MECHANISTIC PROBE | model={args.model} | N={len(rows)} (Flip={n_flipped}, Surv={n_survived}) | rope_theta={rope_theta:.0f}")
    print("=" * 106)

    print(f"\n--- [Part 1] Frozen D3 Span Coverage vs GT Polluted Spans (N={len(d3_ious)}) ---")
    print(f"  Mean IoU={np.mean(d3_ious)*100:.1f}% | Mean GT-Recall={np.mean(d3_recs)*100:.1f}% | Mean Precision={np.mean(d3_precs)*100:.1f}%")
    print(f"  Full-Recall (>=90%)={np.mean([r>=0.9 for r in d3_recs])*100:.1f}% | Partial (1-90%)={np.mean([(0.01<=r<0.9) for r in d3_recs])*100:.1f}% | Miss (<1%)={np.mean([r<0.01 for r in d3_recs])*100:.1f}%")

    print("\n--- [Part 2] Exact Post-RoPE Attention Mass & Frequency-Band Q·K Decomposition (Van -> D5 -4096) ---")
    vm_arr = np.mean(spec_van_mass, axis=0)
    dm_arr = np.mean(spec_d5_mass, axis=0)
    for bname, sl in [("Early (0-25%)", slice(0, l_25)), ("Mid (25-70%)", slice(l_25, l_70)), ("Late (70-100%)", slice(l_70, n_layers))]:
        v_m = float(vm_arr[sl].mean() * 100.0)
        d_m = float(dm_arr[sl].mean() * 100.0)
        drop = (1.0 - d_m / max(1e-6, v_m)) * 100.0
        vh = float(np.mean(spec_van_qk["high"], axis=0)[sl].mean())
        dh = float(np.mean(spec_d5_qk["high"], axis=0)[sl].mean())
        vm_q = float(np.mean(spec_van_qk["mid"], axis=0)[sl].mean())
        dm_q = float(np.mean(spec_d5_qk["mid"], axis=0)[sl].mean())
        vl = float(np.mean(spec_van_qk["low"], axis=0)[sl].mean())
        dl = float(np.mean(spec_d5_qk["low"], axis=0)[sl].mean())
        print(f"  {bname:15s} | AttnMass: {v_m:5.2f}% -> {d_m:5.2f}% (Drop {drop:+5.1f}%) | Q·K High:{vh:+.2f}->{dh:+.2f} | Mid:{vm_q:+.2f}->{dm_q:+.2f} | Low:{vl:+.2f}->{dl:+.2f}")

    print(f"\n--- [Part 3] Attention & MLP Cascade Extinguish (L{l_70}..L{n_layers-1}) + 1-Step Net Utility (Flip={n_flipped}, Surv={n_survived}) ---")
    part3 = {}
    van_a = np.mean(cascade_dA["van"], axis=0)
    van_m = np.mean(cascade_dM["van"], axis=0)
    vna = float(np.minimum(van_a[l_70:], 0.0).sum())
    vnm = float(np.minimum(van_m[l_70:], 0.0).sum())
    print(f"  {'vanilla':18s} | LateNegA={vna:7.2f} | LateNegM={vnm:7.2f}")
    for op in op_names:
        oa = np.mean(cascade_dA[op], axis=0)
        om = np.mean(cascade_dM[op], axis=0)
        ona = float(np.minimum(oa[l_70:], 0.0).sum())
        onm = float(np.minimum(om[l_70:], 0.0).sum())
        ext_a = (1.0 - ona / vna) * 100.0 if abs(vna) > 1e-6 else 0.0
        ext_m = (1.0 - onm / vnm) * 100.0 if abs(vnm) > 1e-6 else 0.0
        w, l = wins[op], losses[op]
        net = w - l
        resc = w / max(1, n_flipped) * 100.0
        brk = l / max(1, n_survived) * 100.0
        part3[op] = {
            "late_neg_a": round(ona, 3), "late_neg_m": round(onm, 3),
            "ext_a_pct": round(ext_a, 1), "ext_m_pct": round(ext_m, 1),
            "wins": w, "losses": l, "net": net, "rescue_pct": round(resc, 1), "break_pct": round(brk, 1),
        }
        print(f"  {op:18s} | ExtA={ext_a:5.1f}% | ExtM={ext_m:5.1f}% | Wins={w:3d}/{n_flipped:3d} ({resc:5.1f}%) | Loss={l:3d}/{n_survived:3d} ({brk:4.1f}%) | NET={net:+4d}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "rope_theta": rope_theta,
                "n_flipped": n_flipped,
                "n_survived": n_survived,
                "part1_d3_coverage": {
                    "mean_iou": round(float(np.mean(d3_ious) * 100.0), 2) if d3_ious else 0.0,
                    "mean_recall": round(float(np.mean(d3_recs) * 100.0), 2) if d3_recs else 0.0,
                    "mean_precision": round(float(np.mean(d3_precs) * 100.0), 2) if d3_precs else 0.0,
                },
                "part2_spectral_van_mass": [round(float(x) * 100.0, 3) for x in vm_arr],
                "part2_spectral_d5_mass": [round(float(x) * 100.0, 3) for x in dm_arr],
                "part2_van_qk": {b: [round(float(x), 4) for x in np.mean(spec_van_qk[b], axis=0)] for b in ("high", "mid", "low")},
                "part2_d5_qk": {b: [round(float(x), 4) for x in np.mean(spec_d5_qk[b], axis=0)] for b in ("high", "mid", "low")},
                "part3_operators": part3,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved CP mechanistic probe results to {out_path}")


if __name__ == "__main__":
    main()
