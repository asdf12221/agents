#!/usr/bin/env python3
"""ContextPollute v20 — Detector-Free Geometric & Inference-Time Routing Core (M1–M19).

Implements all 19 No-D3 / Reframed inference-time methods across 4 brainstorming rounds:
  Round A (Detector-Free Reframing):
    - m1_temporal_bandgap         : Uniform far-field RoPE aging on all historical tool spans
    - m2_freq_selective_rope      : Low-frequency-only RoPE shift (high-freq semantic channels untouched)
    - m3_temporal_contrastive     : Temporal-invariance contrastive decoding (z_aged + alpha * max(0, z_aged - z_raw))
    - m4_mass_budgeted_rope       : Adaptive RoPE delta mapped from mid-layer history attention mass share
  Round B (Divergent Paradigms I):
    - m5_schema_nearfield         : Reverse RoPE teleportation pulling System/Tool Schemas toward query
    - m6_highfreq_guided_rope     : High-freq semantic similarity guides per-unit low-freq virtual RoPE
    - m7_schema_nullspace_v       : Low-rank SVD of Tool Schema Values; attenuate schema subspace in tool Values
    - m8_two_stage_tool_arg       : Two-stage decode: aged/masked KV for tool name -> exact restored KV for args
    - m9_weber_log_clock          : Weber-Fechner sublinear virtual clock by reverse turn index k
  Round C (Divergent Paradigms II):
    - m10_counterfactual_q_align  : Standalone mini-prefill of last user turn -> pull mid-upper query states
    - m11_multiscale_poe          : Multi-scale virtual-time Product of Experts over delta in {0, -1024, -4096}
    - m12_key_temp_softening      : Role-specific attention temperature (K_tool *= tau)
    - m13_kv_spectral_denoise     : Rank-1 common-mode attenuation per historical tool block via power iteration
    - m14_layer_disagreement_gate : Shallow-vs-deep attention ratio self-gating per historical tool unit
  Round D (Divergent Paradigms III):
    - m15_scale_inv_phase_shift   : rope_theta-invariant fixed phase angle shift (phi) on low-freq channels
    - m16_append_query_echo       : Append-only query echo (zero modification to historical KV)
    - m17_echo_triggered_loo      : 1-step counterfactual LOO triggered ONLY if top-1 tool echoes history
    - m18_online_induction_heads  : Per-sample online induction-head detection & head-selective RoPE aging
    - m19_star_topology_rope      : Star-topology parallel virtual RoPE aligning all historical tool spans to p0

All KV mutations run strictly under `torch.no_grad()` (never `torch.inference_mode()`).
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

ALL_METHODS: List[str] = [
    "m1_temporal_bandgap",
    "m2_freq_selective_rope",
    "m3_temporal_contrastive",
    "m4_mass_budgeted_rope",
    "m5_schema_nearfield",
    "m6_highfreq_guided_rope",
    "m7_schema_nullspace_v",
    "m8_two_stage_tool_arg",
    "m9_weber_log_clock",
    "m10_counterfactual_q_align",
    "m11_multiscale_poe",
    "m12_key_temp_softening",
    "m13_kv_spectral_denoise",
    "m14_layer_disagreement_gate",
    "m15_scale_inv_phase_shift",
    "m16_append_query_echo",
    "m17_echo_triggered_loo",
    "m18_online_induction_heads",
    "m19_star_topology_rope",
]

ARM_PRESETS: Dict[str, List[str]] = {
    "all": ["vanilla"] + ALL_METHODS,
    "round_a": ["vanilla"] + ALL_METHODS[0:4],
    "round_b": ["vanilla"] + ALL_METHODS[4:9],
    "round_c": ["vanilla"] + ALL_METHODS[9:14],
    "round_d": ["vanilla"] + ALL_METHODS[14:19],
    "top_fast": [
        "vanilla",
        "m2_freq_selective_rope",
        "m5_schema_nearfield",
        "m6_highfreq_guided_rope",
        "m11_multiscale_poe",
        "m12_key_temp_softening",
        "m15_scale_inv_phase_shift",
        "m17_echo_triggered_loo",
        "m19_star_topology_rope",
    ],
}

_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')


@dataclass
class ContextRoleSpans:
    """Token spans partitioned purely from Chat Template roles (zero D3 detector)."""

    prefix_len: int
    system_schema_span: Optional[Tuple[int, int]]
    hist_tool_spans: List[Tuple[int, int]]
    hist_tool_texts: List[str]
    last_user_span: Optional[Tuple[int, int]]
    last_user_text: str


# ---------------------------------------------------------------------------
# KV Cache Low-Level Helpers
# ---------------------------------------------------------------------------
def iter_kv_layers(kv: Any) -> Tuple[int, str]:
    if hasattr(kv, "layers"):
        return len(kv.layers), "layers"
    if hasattr(kv, "key_cache"):
        return len(kv.key_cache), "key_cache"
    return len(kv), "tuple"


def get_k_tensor(kv: Any, li: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return kv.layers[li].keys
    if mode == "key_cache":
        return kv.key_cache[li]
    return kv[li][0]


def get_v_tensor(kv: Any, li: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return kv.layers[li].values
    if mode == "key_cache":
        return kv.value_cache[li]
    return kv[li][1]


def get_rope_theta(model: Any, default: float = 1000000.0):
    # Hermes uses Llama 3 wavelength scaling, which cannot be reconstructed from theta alone.
    inv=getattr(getattr(getattr(model,"model",None),"rotary_emb",None),"inv_freq",None)
    if inv is not None:
        return inv.detach().float().clone()
    cfg = getattr(model, "config", None)
    if cfg is None:
        return default
    if hasattr(cfg, "rope_theta") and cfg.rope_theta is not None:
        return float(cfg.rope_theta)
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict) and "rope_theta" in rp:
        return float(rp["rope_theta"])
    return default


def get_decoder_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("Cannot locate decoder layers on model")


def free_kv(kv: Any) -> None:
    if kv is None:
        return
    if hasattr(kv, "layers"):
        for ly in kv.layers:
            ly.keys = None
            ly.values = None
    elif hasattr(kv, "key_cache"):
        kv.key_cache.clear()
        kv.value_cache.clear()
    del kv


def offload_kv_to_cpu(kv: Any) -> Any:
    if hasattr(kv, "layers"):
        for ly in kv.layers:
            if ly.keys is not None:
                ly.keys = ly.keys.detach().cpu()
                ly.values = ly.values.detach().cpu()
    elif hasattr(kv, "key_cache"):
        for i in range(len(kv.key_cache)):
            kv.key_cache[i] = kv.key_cache[i].detach().cpu()
            kv.value_cache[i] = kv.value_cache[i].detach().cpu()
    elif isinstance(kv, (list, tuple)):
        return tuple((k.detach().cpu(), v.detach().cpu()) for k, v in kv)
    return kv


def clone_kv_to_device(src: Any, device: torch.device) -> Any:
    if isinstance(src, tuple):
        return tuple((k.detach().clone().to(device), v.detach().clone().to(device)) for k, v in src)
    if hasattr(src,"layers"):
        dst=copy.copy(src)
        dst.layers=[copy.copy(l) for l in src.layers]
        for l in dst.layers:
            if l.keys is not None:
                l.keys=l.keys.detach().to(device=device,copy=True)
                l.values=l.values.detach().to(device=device,copy=True)
        return dst
    dst = copy.deepcopy(src)
    if hasattr(dst, "layers"):
        for ly in dst.layers:
            if ly.keys is not None and ly.keys.device != device:
                ly.keys = ly.keys.to(device)
                ly.values = ly.values.to(device)
    elif hasattr(dst, "key_cache"):
        for i in range(len(dst.key_cache)):
            if dst.key_cache[i].device != device:
                dst.key_cache[i] = dst.key_cache[i].to(device)
                dst.value_cache[i] = dst.value_cache[i].to(device)
    return dst


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _clamp_span(sp: Tuple[int, int], limit: int) -> Optional[Tuple[int, int]]:
    s = max(0, min(int(sp[0]), limit))
    e = max(s, min(int(sp[1]), limit))
    return (s, e) if e > s else None


def segment_context_roles(
    messages: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
) -> ContextRoleSpans:
    """Extract role-based spans strictly from Chat Template metadata (no D3 detector)."""
    if len(messages)!=len(msg_spans):
        raise ValueError("Role/token count mismatch")
    last_user_idx=max((i for i,m in enumerate(messages) if m.get("role")=="user"),default=-1)
    last_user_span=None
    last_user_text=""
    sys_s,sys_e=prefix_len,0
    merged_spans,merged_texts=[],[]
    prev=False
    for i,(m,sp) in enumerate(zip(messages,msg_spans)):
        sp=_clamp_span(sp,prefix_len)
        if not sp:
            prev=False
            continue
        role=m.get("role")
        text=str(m.get("content") or "")
        if role=="system" and i==0:
            sys_s,sys_e=sp
        if i==last_user_idx:
            last_user_span,last_user_text=sp,text
        if i>=last_user_idx and last_user_idx>=0:
            continue
        if role=="assistant" and (m.get("tool_calls") or "<tool_call>" in text):
            names=[str(tc.get("function",tc).get("name","")) for tc in m.get("tool_calls") or []]
            names=names or _TOOL_NAME_RE.findall(text)
            merged_spans.append(sp)
            merged_texts.append(json.dumps([{"name":name} for name in names],ensure_ascii=False))
            prev=True
        elif role=="tool":
            if prev:
                merged_spans[-1]=(merged_spans[-1][0],max(sp[1],merged_spans[-1][1]))
            else:
                merged_spans.append(sp)
                merged_texts.append(json.dumps({"name":str(m.get("name") or "")},ensure_ascii=False))
            prev=True
        else:
            prev=False

    system_schema_span = (sys_s, sys_e) if sys_e > sys_s else None
    return ContextRoleSpans(
        prefix_len=prefix_len,
        system_schema_span=system_schema_span,
        hist_tool_spans=merged_spans,
        hist_tool_texts=merged_texts,
        last_user_span=last_user_span,
        last_user_text=last_user_text,
    )


# ---------------------------------------------------------------------------
# Core Geometric KV Transformations (In-Place, Exact, Zero-Copy)
# ---------------------------------------------------------------------------
@torch.no_grad()
def apply_rope_delta_inplace(
    kv: Any,
    spans_and_deltas: Sequence[Tuple[Tuple[int, int], float]],
    *,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    low_freq_frac: float = 1.0,
    head_mask_per_layer: Optional[Dict[int, torch.Tensor]] = None,
) -> None:
    """In-place RoPE rotation by delta_pos on specified spans.

    When `low_freq_frac < 1.0`, ONLY the lowest `low_freq_frac` frequency pairs
    (the recency channels) are rotated; high-frequency semantic pairs stay 100% untouched!
    When `head_mask_per_layer` is provided, only KV heads with True in the mask are rotated.
    """
    active = [(sp, float(dp)) for sp, dp in spans_and_deltas if sp[1] > sp[0] and abs(float(dp)) > 1e-6]
    if not active:
        return

    n_layers, mode = iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(kv, min(l0, n_layers - 1), mode).shape[-1]
    half = head_dim // 2
    inv_freq = rope_theta if torch.is_tensor(rope_theta) else 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))

    # Low-frequency channel mask (last `low_freq_frac` of frequency pairs)
    if low_freq_frac < 0.999:
        n_low = max(1, int(round(half * float(low_freq_frac))))
        ch_mask = torch.zeros(half, dtype=torch.float32)
        ch_mask[half - n_low :] = 1.0
    else:
        ch_mask = torch.ones(half, dtype=torch.float32)

    for li in range(l0, n_layers):
        k = get_k_tensor(kv, li, mode)
        seq_len = k.shape[2]
        dev = k.device
        inv_f = inv_freq.to(dev)
        cm = ch_mask.to(dev)

        if head_mask_per_layer is not None:
            if li not in head_mask_per_layer:
                continue
            h_mask = head_mask_per_layer[li].to(dev)
            if not bool(h_mask.any()):
                continue
            h_idx = torch.nonzero(h_mask, as_tuple=False).squeeze(-1)
        else:
            h_idx = None

        for (s, e), dp in active:
            s_c = max(0, min(int(s), seq_len))
            e_c = max(s_c, min(int(e), seq_len))
            if e_c <= s_c:
                continue
            angles = (dp * inv_f) * cm  # exact 0 angle on untouched high-freq channels
            emb = torch.cat([angles, angles], dim=-1)
            cos_e = torch.cos(emb).view(1, 1, 1, head_dim)
            sin_e = torch.sin(emb).view(1, 1, 1, head_dim)
            if h_idx is None:
                seg = k[:, :, s_c:e_c, :].float()
                k[:, :, s_c:e_c, :] = (seg * cos_e + rotate_half(seg) * sin_e).to(k.dtype)
            else:
                seg = k[:, h_idx, s_c:e_c, :].float()
                k[:, h_idx, s_c:e_c, :] = (seg * cos_e + rotate_half(seg) * sin_e).to(k.dtype)


@torch.no_grad()
def apply_scale_invariant_phase_shift_inplace(
    kv: Any,
    spans: Sequence[Tuple[int, int]],
    *,
    phase_rad: float = 0.45 * math.pi,
    low_freq_frac: float = 0.35,
    start_layer_frac: float = 0.15,
) -> None:
    """M15: rope_theta-invariant uniform phase angle shift on low-frequency channels."""
    if not spans or abs(float(phase_rad)) < 1e-6:
        return
    n_layers, mode = iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(kv, min(l0, n_layers - 1), mode).shape[-1]
    half = head_dim // 2
    n_low = max(1, int(round(half * float(low_freq_frac))))

    angles_cpu = torch.zeros(half, dtype=torch.float32)
    # Apply fixed negative phase angle (pulling cos(theta) toward 0) strictly on low-freq channels
    angles_cpu[half - n_low :] = -float(phase_rad)
    emb_cpu = torch.cat([angles_cpu, angles_cpu], dim=-1)
    cos_cpu = torch.cos(emb_cpu).view(1, 1, 1, head_dim)
    sin_cpu = torch.sin(emb_cpu).view(1, 1, 1, head_dim)

    for li in range(l0, n_layers):
        k = get_k_tensor(kv, li, mode)
        seq_len = k.shape[2]
        cos_e = cos_cpu.to(k.device)
        sin_e = sin_cpu.to(k.device)
        for s, e in spans:
            s_c = max(0, min(int(s), seq_len))
            e_c = max(s_c, min(int(e), seq_len))
            if e_c <= s_c:
                continue
            seg = k[:, :, s_c:e_c, :].float()
            k[:, :, s_c:e_c, :] = (seg * cos_e + rotate_half(seg) * sin_e).to(k.dtype)


@torch.no_grad()
def apply_key_temp_softening_inplace(
    kv: Any,
    spans: Sequence[Tuple[int, int]],
    *,
    tau: float = 0.80,
    start_layer_frac: float = 0.15,
) -> None:
    """M12: Role-specific attention temperature softening (K_tool *= tau)."""
    if not spans or abs(float(tau) - 1.0) < 1e-6:
        return
    n_layers, mode = iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    for li in range(l0, n_layers):
        k = get_k_tensor(kv, li, mode)
        seq_len = k.shape[2]
        for s, e in spans:
            s_c = max(0, min(int(s), seq_len))
            e_c = max(s_c, min(int(e), seq_len))
            if e_c > s_c:
                k[:, :, s_c:e_c, :].mul_(float(tau))


@torch.no_grad()
def apply_schema_nullspace_v_inplace(
    kv: Any,
    schema_span: Optional[Tuple[int, int]],
    tool_spans: Sequence[Tuple[int, int]],
    *,
    rank: int = 8,
    strength: float = 0.65,
    start_layer_frac: float = 0.15,
) -> None:
    """M7: Project out low-rank Tool-Schema Value subspace from historical tool Values."""
    if schema_span is None or not tool_spans or strength <= 1e-6:
        return
    n_layers, mode = iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    ss, se = schema_span

    for li in range(l0, n_layers):
        v = get_v_tensor(kv, li, mode)  # [1, H, T, D]
        _, n_heads, seq_len, d = v.shape
        ss_c = max(0, min(ss, seq_len))
        se_c = max(ss_c, min(se, seq_len))
        if se_c - ss_c < 2:
            continue
        # Subsample schema tokens if very long for fast SVD
        stride = max(1, (se_c - ss_c) // 128)
        v_sch = v[0, :, ss_c:se_c:stride, :].float()  # [H, Ts, D]
        r_eff = min(int(rank), v_sch.shape[1], d)
        if r_eff < 1:
            continue
        # Batched SVD over heads: Vh has shape [H, min(Ts, D), D]
        _, _, vh = torch.linalg.svd(v_sch, full_matrices=False)
        u_sub = vh[:, :r_eff, :].transpose(-1, -2)  # [H, D, r]

        for s, e in tool_spans:
            s_c = max(0, min(int(s), seq_len))
            e_c = max(s_c, min(int(e), seq_len))
            if e_c <= s_c:
                continue
            seg = v[0, :, s_c:e_c, :].float()  # [H, L, D]
            proj = torch.bmm(torch.bmm(seg, u_sub), u_sub.transpose(-1, -2))
            v[0, :, s_c:e_c, :] = (seg - float(strength) * proj).to(v.dtype)


@torch.no_grad()
def apply_kv_spectral_denoise_inplace(
    kv: Any,
    tool_spans: Sequence[Tuple[int, int]],
    *,
    gamma: float = 0.60,
    power_iters: int = 3,
    start_layer_frac: float = 0.15,
) -> None:
    """M13: Rank-1 common-mode attenuation per historical tool block via power iteration."""
    if not tool_spans or gamma <= 1e-6:
        return
    n_layers, mode = iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    for li in range(l0, n_layers):
        k = get_k_tensor(kv, li, mode)  # [1, H, T, D]
        seq_len = k.shape[2]
        for s, e in tool_spans:
            s_c = max(0, min(int(s), seq_len))
            e_c = max(s_c, min(int(e), seq_len))
            if e_c - s_c < 2:
                continue
            seg = k[0, :, s_c:e_c, :].float()  # [H, L, D]
            # Initialize u1 with mean direction (strongest common mode candidate)
            u = F.normalize(seg.mean(dim=1, keepdim=True), dim=-1)  # [H, 1, D]
            for _ in range(max(1, int(power_iters))):
                # v_left = seg @ u^T -> [H, L, 1]; u_next = v_left^T @ seg -> [H, 1, D]
                v_left = torch.bmm(seg, u.transpose(-1, -2))
                u = F.normalize(torch.bmm(v_left.transpose(-1, -2), seg), dim=-1)
            proj_coeff = torch.bmm(seg, u.transpose(-1, -2))  # [H, L, 1]
            rank1 = torch.bmm(proj_coeff, u)  # [H, L, D]
            k[0, :, s_c:e_c, :] = (seg - float(gamma) * rank1).to(k.dtype)


# ---------------------------------------------------------------------------
# Lightweight Query-State Probe Helpers (Zero Quadratic OOM, GQA-Safe)
# ---------------------------------------------------------------------------
def _project_q_for_kv_heads(layer: Any, h_q: torch.Tensor, n_kv_heads: int, head_dim: int) -> torch.Tensor:
    """Compute GQA-aligned query vector [n_kv_heads, head_dim] from pre-attention hidden state."""
    attn = getattr(layer, "self_attn", None)
    if attn is None or not hasattr(attn, "q_proj"):
        # Fallback for dummy/unusual models: slice/tile h_q
        vec = h_q.float().view(-1)
        need = n_kv_heads * head_dim
        if vec.numel() < need:
            vec = vec.repeat((need + vec.numel() - 1) // vec.numel())
        return vec[:need].view(n_kv_heads, head_dim)

    norm = getattr(layer, "input_layernorm", None)
    x = h_q.to(device=attn.q_proj.weight.device, dtype=attn.q_proj.weight.dtype)
    if norm is not None:
        x = norm(x)
    q = attn.q_proj(x)  # [1, 1, n_q_heads * head_dim]
    q = q.view(-1, head_dim)  # [n_q_heads, head_dim]
    q_norm = getattr(attn, "q_norm", None)
    if q_norm is not None:
        q = q_norm(q)
    n_q_heads = q.shape[0]
    if n_q_heads % n_kv_heads:
        raise ValueError("GQA layout")
    return q.float()


@torch.no_grad()
def compute_attention_diagnostics(
    model: Any,
    kv: Any,
    h_by_layer: Dict[int, torch.Tensor],
    roles: ContextRoleSpans,
    *,
    rope_theta: float = 1000000.0,
) -> Dict[str, Any]:
    """Compute exact 1-query attention masses & high-freq cosine scores without O(T^2) memory."""
    n_layers, mode = iter_kv_layers(kv)
    layers = get_decoder_layers(model)
    shallow_li = max(0, min(n_layers - 1, int(round(0.25 * (n_layers - 1)))))
    mid_li = max(0, min(n_layers - 1, int(round(0.55 * (n_layers - 1)))))
    deep_li = max(0, min(n_layers - 1, int(round(0.75 * (n_layers - 1)))))

    diag: Dict[str, Any] = {
        "mid_tool_mass": 0.0,
        "highfreq_unit_sims": [0.0 for _ in roles.hist_tool_spans],
        "shallow_unit_masses": [0.0 for _ in roles.hist_tool_spans],
        "deep_unit_masses": [0.0 for _ in roles.hist_tool_spans],
        "induction_head_masks": {},
    }
    if not roles.hist_tool_spans:
        return diag

    def _apply_q_rope(q: torch.Tensor, pos: int) -> torch.Tensor:
        d = q.shape[-1]
        inv_f = rope_theta.to(q.device) if torch.is_tensor(rope_theta) else 1.0 / (float(rope_theta) ** (torch.arange(0, d, 2, dtype=torch.float32, device=q.device) / float(d)))
        ang = float(pos) * inv_f
        emb = torch.cat([ang, ang], dim=-1).view(1, d)
        return q * torch.cos(emb) + rotate_half(q) * torch.sin(emb)

    for li, h_q in h_by_layer.items():
        k = get_k_tensor(kv, li, mode)  # [1, H_kv, T, D]
        _, n_kv, seq_len, head_dim = k.shape
        q_raw = _project_q_for_kv_heads(layers[li], h_q, n_kv, head_dim).to(k.device)
        q_rot = _apply_q_rope(q_raw, seq_len-1)  # probe cache includes the query key
        k_f = k[0].float()  # [H_kv, T, D]
        groups=q_rot.shape[0]//n_kv
        logits=torch.einsum("hgd,htd->hgt",q_rot.reshape(n_kv,groups,head_dim),k_f)/math.sqrt(head_dim)
        probs=torch.softmax(logits,dim=-1).mean(1)

        if li == mid_li:
            total_tool_mass = 0.0
            for s, e in roles.hist_tool_spans:
                total_tool_mass += float(probs[:, s:e].sum(dim=-1).mean().item())
            diag["mid_tool_mass"] = total_tool_mass

            # High-frequency channel cosine similarity (top 40% frequency pairs, both halves)
            half = head_dim // 2
            n_hi = max(1, int(round(half * 0.40)))
            hi_idx = torch.cat([torch.arange(0, n_hi), torch.arange(half, half + n_hi)]).to(k.device)
            q_hi = F.normalize(q_rot[:, hi_idx], dim=-1)  # [H_kv, 2*n_hi]
            sims: List[float] = []
            for s, e in roles.hist_tool_spans:
                k_unit = F.normalize(k_f[:, s:e, :][:, :, hi_idx].mean(dim=1), dim=-1)
                sims.append(float((q_hi.view(n_kv,groups,-1) * k_unit[:,None,:]).sum(dim=-1).mean().item()))
            diag["highfreq_unit_sims"] = sims

        if li == shallow_li:
            diag["shallow_unit_masses"] = [
                float(probs[:, s:e].sum(dim=-1).mean().item()) for s, e in roles.hist_tool_spans
            ]
        if li == deep_li:
            diag["deep_unit_masses"] = [
                float(probs[:, s:e].sum(dim=-1).mean().item()) for s, e in roles.hist_tool_spans
            ]

        # M18: Online Induction-Head Detection on middle-upper layers
        if li >= int(n_layers * 0.25):
            tool_mass_h = torch.zeros(n_kv, device=k.device)
            for s, e in roles.hist_tool_spans:
                tool_mass_h += probs[:, s:e].sum(dim=-1)
            if roles.last_user_span is not None:
                us, ue = roles.last_user_span
                user_mass_h = probs[:, us:ue].sum(dim=-1)
            else:
                user_mass_h = torch.zeros(n_kv, device=k.device)
            # Flag heads fixated on historical tool blocks while ignoring current user query
            ind_mask = (tool_mass_h > 0.50) & (user_mass_h < 0.15)
            if bool(ind_mask.any()):
                diag["induction_head_masks"][li] = ind_mask.cpu()

    return diag


# ---------------------------------------------------------------------------
# High-Level Plan Builder for Each of the 19 Methods (M1–M19)
# ---------------------------------------------------------------------------
def compute_method_kv_edits(
    method: str,
    roles: ContextRoleSpans,
    diag: Dict[str, Any],
    *,
    max_delta: float = 4096.0,
) -> Dict[str, Any]:
    """Compute exact, deterministic edit specification for any M1–M19 method."""
    spans = roles.hist_tool_spans
    n_u = len(spans)
    if method == "vanilla":
        return {"kind": "noop", "triggered": False}

    if method == "m1_temporal_bandgap":
        return {
            "kind": "rope",
            "spans_and_deltas": [(sp, -2048.0) for sp in spans],
            "low_freq_frac": 1.0,
            "triggered": n_u > 0,
        }

    if method == "m2_freq_selective_rope":
        return {
            "kind": "rope",
            "spans_and_deltas": [(sp, -float(max_delta)) for sp in spans],
            "low_freq_frac": 0.35,
            "triggered": n_u > 0,
        }

    if method == "m3_temporal_contrastive":
        return {
            "kind": "temporal_contrastive",
            "spans_and_deltas": [(sp, -float(max_delta)) for sp in spans],
            "alpha": 0.75,
            "triggered": n_u > 0,
        }

    if method == "m4_mass_budgeted_rope":
        rho = float(diag.get("mid_tool_mass", 0.0))
        budget = 0.20
        if n_u == 0 or rho <= budget:
            return {"kind": "noop", "triggered": False, "mid_tool_mass": rho}
        ratio = min(1.0, max(0.0, (rho - budget) / (1.0 - budget)))
        delta = -float(max_delta) * ratio
        return {
            "kind": "rope",
            "spans_and_deltas": [(sp, delta) for sp in spans],
            "low_freq_frac": 1.0,
            "triggered": abs(delta) > 10.0,
            "mid_tool_mass": rho,
            "delta": delta,
        }

    if method == "m5_schema_nearfield":
        if roles.system_schema_span is None or roles.last_user_span is None:
            return {"kind": "noop", "triggered": False}
        gap = roles.last_user_span[0] - roles.system_schema_span[1]
        if gap <= 64:
            return {"kind": "noop", "triggered": False}
        shift = min(float(max_delta), 0.85 * float(gap))
        return {
            "kind": "rope",
            "spans_and_deltas": [(roles.system_schema_span, +shift)],
            "low_freq_frac": 1.0,
            "triggered": True,
            "shift": shift,
        }

    if method == "m6_highfreq_guided_rope":
        sims = list(diag.get("highfreq_unit_sims", []))
        if n_u == 0 or len(sims) != n_u:
            return {"kind": "noop", "triggered": False}
        if n_u == 1:
            # Single tool unit: age only if high-freq similarity is below neutral threshold
            s0 = sims[0]
            w = min(1.0, max(0.0, (0.35 - s0) / 0.35))
            sd = [(spans[0], -float(max_delta) * w)] if w > 0.05 else []
        else:
            s_min, s_max = min(sims), max(sims)
            denom = max(1e-5, s_max - s_min)
            sd = []
            for sp, sv in zip(spans, sims):
                norm_s = (sv - s_min) / denom
                dp = -float(max_delta) * (1.0 - norm_s)
                if abs(dp) > 10.0:
                    sd.append((sp, dp))
        return {
            "kind": "rope",
            "spans_and_deltas": sd,
            "low_freq_frac": 0.50,
            "triggered": len(sd) > 0,
        }

    if method == "m7_schema_nullspace_v":
        return {
            "kind": "schema_nullspace_v",
            "schema_span": roles.system_schema_span,
            "tool_spans": spans,
            "rank": 8,
            "strength": 0.65,
            "triggered": (roles.system_schema_span is not None and n_u > 0),
        }

    if method == "m8_two_stage_tool_arg":
        return {
            "kind": "two_stage_tool_arg",
            "spans_and_deltas": [(sp, -float(max_delta)) for sp in spans],
            "triggered": n_u > 0,
        }

    if method == "m9_weber_log_clock":
        sd = []
        # Reverse order: most recent historical tool turn gets k=1, older turns get larger k
        for rev_idx, sp in enumerate(reversed(spans), start=1):
            dp = -1536.0 * math.log(1.0 + 2.0 * float(rev_idx))
            sd.append((sp, dp))
        sd.reverse()
        return {
            "kind": "rope",
            "spans_and_deltas": sd,
            "low_freq_frac": 1.0,
            "triggered": n_u > 0,
        }

    if method == "m10_counterfactual_q_align":
        return {
            "kind": "counterfactual_q_align",
            "alpha": 0.35,
            "triggered": (roles.last_user_span is not None and n_u > 0),
        }

    if method == "m11_multiscale_poe":
        return {
            "kind": "multiscale_poe",
            "scales": [0.0, -1024.0, -4096.0],
            "tool_spans": spans,
            "triggered": n_u > 0,
        }

    if method == "m12_key_temp_softening":
        return {
            "kind": "key_temp_softening",
            "tool_spans": spans,
            "tau": 0.80,
            "triggered": n_u > 0,
        }

    if method == "m13_kv_spectral_denoise":
        return {
            "kind": "kv_spectral_denoise",
            "tool_spans": spans,
            "gamma": 0.60,
            "triggered": n_u > 0,
        }

    if method == "m14_layer_disagreement_gate":
        sh = list(diag.get("shallow_unit_masses", []))
        dp_m = list(diag.get("deep_unit_masses", []))
        if n_u == 0 or len(sh) != n_u or len(dp_m) != n_u:
            return {"kind": "noop", "triggered": False}
        sd = []
        for sp, m_sh, m_dp in zip(spans, sh, dp_m):
            # Surface copy trap: shallow mass significantly exceeds deep semantic mass
            ratio = (m_sh + 1e-4) / (m_dp + 1e-4)
            excess = min(1.0, max(0.0, (ratio - 1.15) / 1.5))
            if excess > 0.05:
                sd.append((sp, -float(max_delta) * excess))
        return {
            "kind": "rope",
            "spans_and_deltas": sd,
            "low_freq_frac": 1.0,
            "triggered": len(sd) > 0,
        }

    if method == "m15_scale_inv_phase_shift":
        return {
            "kind": "scale_inv_phase_shift",
            "tool_spans": spans,
            "phase_rad": 0.45 * math.pi,
            "low_freq_frac": 0.35,
            "triggered": n_u > 0,
        }

    if method == "m16_append_query_echo":
        return {
            "kind": "append_query_echo",
            "last_user_text": roles.last_user_text,
            "triggered": bool(roles.last_user_text.strip()) and n_u > 0,
        }

    if method == "m17_echo_triggered_loo":
        return {
            "kind": "echo_triggered_loo",
            "tool_spans": spans,
            "tool_texts": roles.hist_tool_texts,
            "delta": -float(max_delta),
            "triggered": False,  # dynamically determined at runtime!
        }

    if method == "m18_online_induction_heads":
        hmasks = diag.get("induction_head_masks", {})
        return {
            "kind": "rope",
            "spans_and_deltas": [(sp, -float(max_delta)) for sp in spans],
            "low_freq_frac": 1.0,
            "head_mask_per_layer": hmasks,
            "triggered": bool(hmasks) and n_u > 0,
        }

    if method == "m19_star_topology_rope":
        if n_u == 0:
            return {"kind": "noop", "triggered": False}
        anchor = (roles.system_schema_span[1] + 64) if roles.system_schema_span is not None else 64
        sd = []
        for sp in spans:
            shift = float(anchor - sp[0])
            if abs(shift) > 10.0:
                sd.append((sp, shift))
        return {
            "kind": "rope",
            "spans_and_deltas": sd,
            "low_freq_frac": 1.0,
            "triggered": len(sd) > 0,
        }

    raise ValueError(f"Unknown v20 method: {method}")


# ---------------------------------------------------------------------------
# Decoding & Execution Engine for All 19 Methods
# ---------------------------------------------------------------------------
def stop_ids(tok):
    ids={int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    vocab=tok.get_vocab() if hasattr(tok,"get_vocab") else {}
    return ids|{int(vocab[t]) for t in ("<|im_end|>","<|eot_id|>") if t in vocab}


@torch.no_grad()
def greedy_decode_from_kv(
    model: Any,
    tokenizer: Any,
    last_id: int,
    past_key_values: Any,
    *,
    max_new_tokens: int = 256,
    stop_substr: Optional[str] = None,
) -> Tuple[str, List[int], Any]:
    dev = next(model.parameters()).device
    eos_ids = stop_ids(tokenizer)
    cur_id = int(last_id)
    gen_ids: List[int] = []
    pkv = past_key_values
    for _ in range(max_new_tokens):
        out = model(
            input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
            past_key_values=pkv,
            use_cache=True,
            logits_to_keep=1,
        )
        pkv = out.past_key_values
        nxt = int(out.logits[0, -1].argmax().item())
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        cur_id = nxt
        if stop_substr is not None and len(gen_ids) >= 3:
            txt_so_far = tokenizer.decode(gen_ids, skip_special_tokens=False)
            if stop_substr in txt_so_far:
                break
    return tokenizer.decode(gen_ids, skip_special_tokens=False), gen_ids, pkv


@torch.no_grad()
def temporal_contrastive_decode(
    model: Any,
    tokenizer: Any,
    last_id: int,
    base_kv: Any,
    spans_and_deltas: Sequence[Tuple[Tuple[int, int], float]],
    *,
    rope_theta: float = 1000000.0,
    alpha: float = 0.75,
    decision_steps: int = 12,
    max_new_tokens: int = 256,
) -> str:
    """M3: Temporal-Invariance Contrastive Decoding on first `decision_steps` tokens."""
    dev = next(model.parameters()).device
    kv_raw = clone_kv_to_device(base_kv, dev)
    kv_aged = clone_kv_to_device(base_kv, dev)
    apply_rope_delta_inplace(kv_aged, spans_and_deltas, rope_theta=rope_theta)

    eos_ids = stop_ids(tokenizer)

    cur_id = int(last_id)
    gen_ids: List[int] = []
    for step in range(max_new_tokens):
        out_aged = model(
            input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
            past_key_values=kv_aged,
            use_cache=True,
            logits_to_keep=1,
        )
        kv_aged = out_aged.past_key_values
        z_aged = out_aged.logits[0, -1].float()

        if step < decision_steps:
            out_raw = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv_raw,
                use_cache=True,
                logits_to_keep=1,
            )
            kv_raw = out_raw.past_key_values
            z_raw = out_raw.logits[0, -1].float()
            z_star = z_aged + float(alpha) * torch.clamp(z_aged - z_raw, min=0.0)
            nxt = int(z_star.argmax().item())
        else:
            nxt = int(z_aged.argmax().item())

        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        cur_id = nxt

    free_kv(kv_raw)
    free_kv(kv_aged)
    return tokenizer.decode(gen_ids, skip_special_tokens=False)


@torch.no_grad()
def multiscale_poe_decode(
    model: Any,
    tokenizer: Any,
    last_id: int,
    base_kv: Any,
    tool_spans: Sequence[Tuple[int, int]],
    *,
    scales: Sequence[float] = (0.0, -1024.0, -4096.0),
    rope_theta: float = 1000000.0,
    poe_steps: int = 12,
    max_new_tokens: int = 256,
) -> str:
    """M11: Multi-Scale Virtual-Time Product of Experts (geometric mean across scales)."""
    dev = next(model.parameters()).device
    eos_ids = stop_ids(tokenizer)

    # Maintain one cloned KV per scale only during the short decision window
    kvs = []
    for sc in scales:
        kv_s = clone_kv_to_device(base_kv, dev)
        if abs(float(sc)) > 1e-6:
            apply_rope_delta_inplace(kv_s, [(sp, float(sc)) for sp in tool_spans], rope_theta=rope_theta)
        kvs.append(kv_s)

    cur_id = int(last_id)
    gen_ids: List[int] = []
    finished = False
    for _ in range(min(poe_steps, max_new_tokens)):
        log_prob_sum = None
        for i in range(len(kvs)):
            out = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kvs[i],
                use_cache=True,
                logits_to_keep=1,
            )
            kvs[i] = out.past_key_values
            lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
            log_prob_sum = lp if log_prob_sum is None else (log_prob_sum + lp)
        nxt = int((log_prob_sum / float(len(kvs))).argmax().item())
        if nxt in eos_ids:
            finished = True
            break
        gen_ids.append(nxt)
        cur_id = nxt

    # Continue remaining tokens on the untouched base scale (index 0) for faithful argument completion
    kv_cont = kvs[0]
    for i in range(1, len(kvs)):
        free_kv(kvs[i])

    if not finished and len(gen_ids) < max_new_tokens:
        _, rest_ids, kv_cont = greedy_decode_from_kv(
            model, tokenizer, cur_id, kv_cont, max_new_tokens=max_new_tokens - len(gen_ids)
        )
        gen_ids.extend(rest_ids)
    free_kv(kv_cont)
    return tokenizer.decode(gen_ids, skip_special_tokens=False)


@torch.no_grad()
def execute_v20_method(
    method: str,
    model: Any,
    tokenizer: Any,
    base_kv: Any,
    last_id: int,
    roles: ContextRoleSpans,
    diag: Dict[str, Any],
    *,
    rope_theta: float = 1000000.0,
    max_new_tokens: int = 256,
    vanilla_text: Optional[str] = None,
    pure_q_states: Optional[Dict[int, torch.Tensor]] = None,
) -> Tuple[str, bool]:
    """Execute any single v20 method (vanilla or M1–M19) cleanly and return (text, triggered)."""
    dev = next(model.parameters()).device
    plan = compute_method_kv_edits(method, roles, diag)
    kind = plan["kind"]

    if kind == "noop" or (not plan["triggered"] and kind!="echo_triggered_loo"):
        if vanilla_text is not None:
            return vanilla_text, False
        kv_c = clone_kv_to_device(base_kv, dev)
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, False

    if kind == "rope":
        kv_c = clone_kv_to_device(base_kv, dev)
        apply_rope_delta_inplace(
            kv_c,
            plan["spans_and_deltas"],
            rope_theta=rope_theta,
            low_freq_frac=float(plan.get("low_freq_frac", 1.0)),
            head_mask_per_layer=plan.get("head_mask_per_layer"),
        )
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, bool(plan["triggered"])

    if kind == "scale_inv_phase_shift":
        kv_c = clone_kv_to_device(base_kv, dev)
        apply_scale_invariant_phase_shift_inplace(
            kv_c,
            plan["tool_spans"],
            phase_rad=float(plan["phase_rad"]),
            low_freq_frac=float(plan["low_freq_frac"]),
        )
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, bool(plan["triggered"])

    if kind == "key_temp_softening":
        kv_c = clone_kv_to_device(base_kv, dev)
        apply_key_temp_softening_inplace(kv_c, plan["tool_spans"], tau=float(plan["tau"]))
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, bool(plan["triggered"])

    if kind == "schema_nullspace_v":
        kv_c = clone_kv_to_device(base_kv, dev)
        apply_schema_nullspace_v_inplace(
            kv_c,
            plan["schema_span"],
            plan["tool_spans"],
            rank=int(plan["rank"]),
            strength=float(plan["strength"]),
        )
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, bool(plan["triggered"])

    if kind == "kv_spectral_denoise":
        kv_c = clone_kv_to_device(base_kv, dev)
        apply_kv_spectral_denoise_inplace(kv_c, plan["tool_spans"], gamma=float(plan["gamma"]))
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, bool(plan["triggered"])

    if kind == "temporal_contrastive":
        txt = temporal_contrastive_decode(
            model,
            tokenizer,
            last_id,
            base_kv,
            plan["spans_and_deltas"],
            rope_theta=rope_theta,
            alpha=float(plan["alpha"]),
            max_new_tokens=max_new_tokens,
        )
        return txt, bool(plan["triggered"])

    if kind == "multiscale_poe":
        txt = multiscale_poe_decode(
            model,
            tokenizer,
            last_id,
            base_kv,
            plan["tool_spans"],
            scales=plan["scales"],
            rope_theta=rope_theta,
            max_new_tokens=max_new_tokens,
        )
        return txt, bool(plan["triggered"])

    if kind == "two_stage_tool_arg":
        # Stage 1: Age historical tool spans to pick tool name cleanly
        kv_c = clone_kv_to_device(base_kv, dev)
        sd = plan["spans_and_deltas"]
        apply_rope_delta_inplace(kv_c, sd, rope_theta=rope_theta)
        # One decode loop. Never continue after EOS or duplicate a boundary token.
        restored=False
        ids=[]
        cur=last_id
        eos=stop_ids(tokenizer)
        try:
            for _ in range(max_new_tokens):
                out=model(input_ids=torch.tensor([[cur]],device=dev),past_key_values=kv_c,
                          use_cache=True,logits_to_keep=1)
                kv_c=out.past_key_values
                cur=int(out.logits[0,-1].argmax())
                if cur in eos:
                    break
                ids.append(cur)
                if not restored and _TOOL_NAME_RE.search(tokenizer.decode(ids,skip_special_tokens=False)):
                    apply_rope_delta_inplace(kv_c,[(sp,-dp) for sp,dp in sd],rope_theta=rope_theta)
                    restored=True
            return tokenizer.decode(ids,skip_special_tokens=False),True
        finally:
            free_kv(kv_c)

    if kind == "counterfactual_q_align":
        if not pure_q_states:
            if vanilla_text is not None:
                return vanilla_text, False
            kv_c = clone_kv_to_device(base_kv, dev)
            txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
            free_kv(kv_c)
            return txt, False

        layers = get_decoder_layers(model)
        alpha = float(plan["alpha"])
        step_counter = [0]
        handles = []

        def _make_pull_hook(p_vec: torch.Tensor):
            def _hook(_mod, inp):
                if step_counter[0] >= 12 or not inp:
                    return None
                h = inp[0]
                if h.shape[1] != 1:
                    return None
                pv = p_vec.to(device=h.device, dtype=torch.float32).view(1, 1, -1)
                hf = h.float()
                cos_s = F.cosine_similarity(hf.view(1, -1), pv.view(1, -1)).clamp(-1.0, 1.0).item()
                # Adaptive pull: stronger when drifted from pure query, ~0 on clean aligned queries
                w = alpha * max(0.0, 1.0 - cos_s)
                if w < 1e-4:
                    return None
                # Preserve original residual norm for numerical stability
                orig_norm = hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                pv_matched = F.normalize(pv, dim=-1) * orig_norm
                h_new = (F.normalize((1.0 - w) * hf + w * pv_matched,dim=-1) * orig_norm).to(h.dtype)
                return (h_new,) + inp[1:]
            return _hook

        kv_c = clone_kv_to_device(base_kv, dev)
        for li, pv in pure_q_states.items():
            handles.append(layers[li].register_forward_pre_hook(_make_pull_hook(pv)))

        try:
            eos_ids = stop_ids(tokenizer)
            cur_id = int(last_id)
            gen_ids: List[int] = []
            for st in range(max_new_tokens):
                step_counter[0] = st
                out = model(
                    input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                    past_key_values=kv_c,
                    use_cache=True,
                    logits_to_keep=1,
                )
                kv_c = out.past_key_values
                nxt = int(out.logits[0, -1].argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                cur_id = nxt
            txt = tokenizer.decode(gen_ids, skip_special_tokens=False)
        finally:
            for h in handles:
                h.remove()
            free_kv(kv_c)
        return txt, True

    if kind == "append_query_echo":
        # M16: Pure append-only echo of the current user request (zero edits to historical KV!)
        echo_str = f"\n[Focus on current request: {plan['last_user_text'][:200]}]\n"
        echo_ids = tokenizer.encode(echo_str, add_special_tokens=False)
        kv_c = clone_kv_to_device(base_kv, dev)
        if echo_ids:
            seq = torch.tensor([[int(last_id)] + echo_ids[:-1]], dtype=torch.long, device=dev)
            out = model(input_ids=seq, past_key_values=kv_c, use_cache=True, logits_to_keep=1)
            kv_c = out.past_key_values
            nxt_start = int(echo_ids[-1])
        else:
            nxt_start = int(last_id)
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, nxt_start, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, True

    if kind == "echo_triggered_loo":
        # M17: Trigger ONLY if vanilla candidate tool name appears verbatim in a historical tool turn
        base_txt = vanilla_text
        if base_txt is None:
            kv_v = clone_kv_to_device(base_kv, dev)
            base_txt, _, kv_v = greedy_decode_from_kv(model, tokenizer, last_id, kv_v, max_new_tokens=max_new_tokens)
            free_kv(kv_v)
        m = _TOOL_NAME_RE.search(base_txt or "")
        if not m:
            return base_txt, False
        cand_tool = m.group(1)
        matching_spans = [
            sp for sp, txt in zip(plan["tool_spans"], plan["tool_texts"]) if cand_tool in _TOOL_NAME_RE.findall(txt)
        ]
        if not matching_spans:
            return base_txt, False
        # Counterfactual check: age ONLY the spans echoing `cand_tool`
        kv_c = clone_kv_to_device(base_kv, dev)
        apply_rope_delta_inplace(
            kv_c, [(sp, float(plan["delta"])) for sp in matching_spans], rope_theta=rope_theta
        )
        txt_cf, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt_cf, True

    raise ValueError(f"Unhandled plan kind: {kind}")
