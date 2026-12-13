#!/usr/bin/env python3
"""ContextPollute v21 — 10 Zero-Training Cross-Dataset Gating Schemes (G1–G10).

Designed for zero overfitting across ContextPollute OOD-600 (polluted + clean),
BFCL Multi-Turn, ToolSandbox, and HammerBench. Every gate is 100% training-free,
dataset-agnostic, and pluggable onto any RoPE actuator (D5, Frequency-Selective,
or Scale-Invariant Phase Shift).

10 Cross-Dataset Gates:
  Batch 1:
    - g1_low_entropy_prior_conflict : Trigger iff full vs no-history Top-1 conflicts AND prior entropy is low
    - g2_mild_perturbation_fragility: Probe -512 RoPE -> continuous delta scaled by JS(p_0 || p_-512)
    - g3_logit_lens_layer_conflict  : 0-extra-forward JS(p_mid || p_final) via model's own norm + lm_head
    - g4_tug_of_war_density         : Length-normalized attention density ratio Mass(H_i)/log(1+|H_i|) vs U_t
    - g5_entity_grounding_shield    : IDF/rare-token entity overlap locks grounded units (gate=0), ages ungrounded
  Batch 2:
    - g6_rope_vs_nope_agreement     : Trigger iff argmax(p_RoPE) != argmax(p_NoPE) (position hijacked semantics)
    - g7_turn_order_permutation     : Swap/reverse historical tool virtual positions -> trigger if JS(p_0||p_rev) high
    - g8_intent_shift_archiving     : Cosine(U_t, U_{t-1}) in embedding space -> archive on topic shift, keep on continuation
    - g9_attention_concentration    : Dimensionless concentration 1 - H_hist/log(K) -> age only monopolizing unit
    - g10_low_prior_high_lift       : Trigger iff full Top-1 had near-zero prior (<0.08) & >5x lift without entity grounding

All KV mutations run strictly under `torch.no_grad()` (never `torch.inference_mode()`).
"""
from __future__ import annotations

import copy
import gc
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

ALL_GATES: List[str] = [
    "g1_low_entropy_prior_conflict",
    "g2_mild_perturbation_fragility",
    "g3_logit_lens_layer_conflict",
    "g4_tug_of_war_density",
    "g5_entity_grounding_shield",
    "g6_rope_vs_nope_agreement",
    "g7_turn_order_permutation",
    "g8_intent_shift_archiving",
    "g9_attention_concentration",
    "g10_low_prior_high_lift",
]

GATE_PRESETS: Dict[str, List[str]] = {
    "all": ["vanilla"] + ALL_GATES,
    "batch1": ["vanilla"] + ALL_GATES[0:5],
    "batch2": ["vanilla"] + ALL_GATES[5:10],
    "top_cross": [
        "vanilla",
        "g1_low_entropy_prior_conflict",
        "g2_mild_perturbation_fragility",
        "g6_rope_vs_nope_agreement",
        "g8_intent_shift_archiving",
    ],
}

_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]{3,}")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "your", "you", "are",
    "was", "were", "can", "could", "would", "should", "please", "help", "need", "want",
    "about", "into", "their", "there", "what", "which", "when", "where", "how", "will",
    "true", "false", "null", "none", "status", "result", "error", "data", "message",
    "name", "arguments", "type", "content", "value", "items", "list", "info", "success",
}


@dataclass
class CrossDatasetRoles:
    prefix_len: int
    system_schema_span: Optional[Tuple[int, int]]
    hist_tool_spans: List[Tuple[int, int]]
    hist_tool_texts: List[str]
    prev_user_spans: List[Tuple[int, int]]
    last_user_span: Optional[Tuple[int, int]]
    last_user_text: str


# ---------------------------------------------------------------------------
# KV Cache & Model Introspection Helpers
# ---------------------------------------------------------------------------
from joint_config import V20
from kv_geometry_core import (iter_kv_layers,get_k_tensor,get_rope_theta,get_decoder_layers,
    free_kv,clone_kv_to_device,offload_kv_to_cpu,rotate_half,segment_context_roles,
    _project_q_for_kv_heads,apply_rope_delta_inplace,greedy_decode_from_kv)

def segment_cross_dataset_roles(messages,msg_spans,prefix_len):
    # Keep the exact v20 unit boundaries, including consecutive tool calls.
    r=segment_context_roles(messages,msg_spans,prefix_len)
    users=[(int(a),min(int(b),prefix_len)) for m,(a,b) in zip(messages,msg_spans)
           if m.get("role")=="user" and a<min(b,prefix_len)]
    texts=[]
    for a,b in r.hist_tool_spans:
        texts.append(" ".join(str(m.get("content") or "")+" "+str(m.get("tool_calls") or "")
             for m,(x,y) in zip(messages,msg_spans) if x<b and y>a and m.get("role") in ("assistant","tool")))
    return CrossDatasetRoles(prefix_len,r.system_schema_span,r.hist_tool_spans,texts,
                             users[:-1],r.last_user_span,r.last_user_text)

@torch.no_grad()
def apply_scale_inv_phase_weighted_inplace(
    kv: Any,
    spans_and_weights: Sequence[Tuple[Tuple[int, int], float]],
    *,
    max_phase_rad: float = 0.45 * math.pi,
    low_freq_frac: float = 0.35,
    start_layer_frac: float = 0.15,
) -> None:
    active = [(sp, float(w)) for sp, w in spans_and_weights if sp[1] > sp[0] and abs(float(w)) > 1e-4]
    if not active:
        return
    n_layers, mode = iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(kv, min(l0, n_layers - 1), mode).shape[-1]
    half = head_dim // 2
    n_low = max(1, int(round(half * float(low_freq_frac))))

    for li in range(l0, n_layers):
        k = get_k_tensor(kv, li, mode)
        seq_len = k.shape[2]
        for (s, e), w in active:
            s_c = max(0, min(int(s), seq_len))
            e_c = max(s_c, min(int(e), seq_len))
            if e_c <= s_c:
                continue
            ang = torch.zeros(half, dtype=torch.float32, device=k.device)
            ang[half - n_low :] = -float(max_phase_rad) * float(w)
            emb = torch.cat([ang, ang], dim=-1)
            cos_e = torch.cos(emb).view(1, 1, 1, head_dim)
            sin_e = torch.sin(emb).view(1, 1, 1, head_dim)
            seg = k[:, :, s_c:e_c, :].float()
            k[:, :, s_c:e_c, :] = (seg * cos_e + rotate_half(seg) * sin_e).to(k.dtype)


@torch.no_grad()
def apply_actuator_inplace(
    kv: Any,
    spans_and_weights: Sequence[Tuple[Tuple[int, int], float]],
    *,
    actuator: str = "d5_neg4096",
    max_delta: float = 4096.0,
    rope_theta: float = 1000000.0,
) -> None:
    """Apply the chosen RoPE actuator weighted by gate strength w in [0, 1]."""
    active = [(sp, min(1.0, max(0.0, float(w)))) for sp, w in spans_and_weights if float(w) > 0.02]
    if not active:
        return
    if actuator == "d5_neg4096":
        apply_rope_delta_inplace(
            kv, [(sp, -float(max_delta) * w) for sp, w in active], rope_theta=rope_theta, low_freq_frac=1.0
        )
    elif actuator == "freq_selective":
        apply_rope_delta_inplace(
            kv, [(sp, -float(max_delta) * w) for sp, w in active], rope_theta=rope_theta, low_freq_frac=0.35
        )
    elif actuator == "scale_inv_phase":
        apply_scale_inv_phase_weighted_inplace(kv, active, max_phase_rad=0.45 * math.pi, low_freq_frac=0.35)
    else:
        raise ValueError(f"Unknown actuator: {actuator}")


# ---------------------------------------------------------------------------
# Distribution & Entity Utilities (Pure Dimensionless Quantities)
# ---------------------------------------------------------------------------
def js_divergence(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    """Bounded Jensen-Shannon divergence in [0, ln(2)] (~[0, 0.693])."""
    p = F.softmax(logits_p.float(), dim=-1).clamp(min=1e-10)
    q = F.softmax(logits_q.float(), dim=-1).clamp(min=1e-10)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum().item()
    kl_qm = (q * (q.log() - m.log())).sum().item()
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def shannon_entropy(logits: torch.Tensor) -> float:
    lp = F.log_softmax(logits.float(), dim=-1)
    p = lp.exp()
    return float(-(p * lp).sum().item())


def compute_entity_grounding_scores(last_user_text: str, hist_tool_texts: Sequence[str]) -> List[float]:
    """G5: IDF/rare-entity overlap score g_i in [0, 1] between current user query and each tool turn."""
    if not hist_tool_texts:
        return []
    q_toks = {t.lower() for t in _WORD_RE.findall(last_user_text or "") if t.lower() not in _STOPWORDS}
    if not q_toks:
        return [0.0 for _ in hist_tool_texts]

    doc_sets = [
        {t.lower() for t in _WORD_RE.findall(txt or "") if t.lower() not in _STOPWORDS}
        for txt in hist_tool_texts
    ]
    n_docs = len(doc_sets)
    # Weight tokens with digits/IDs/paths higher and downweight tokens appearing in every turn
    q_weights: Dict[str, float] = {}
    for t in q_toks:
        df = sum(1 for ds in doc_sets if t in ds)
        idf = math.log(1.0 + (n_docs + 1.0) / (df + 0.5))
        entity_bonus = 2.0 if any(c.isdigit() or c in "_/:-" for c in t) else 1.0
        q_weights[t] = idf * entity_bonus
    denom = max(1e-6, sum(q_weights.values()))

    scores: List[float] = []
    for ds in doc_sets:
        overlap_w = sum(w for t, w in q_weights.items() if t in ds)
        scores.append(min(1.0, overlap_w / denom))
    return scores
@torch.no_grad()
def compute_shared_gate_signals(
    model: Any,
    base_kv: Any,
    prefix_ids: Sequence[int],
    last_id: int,
    roles: CrossDatasetRoles,
    *,
    rope_theta: float = 1000000.0,
    active_gates: Sequence[str] = ALL_GATES,
    no_history_ids=None,
) -> Dict[str, Any]:
    """Compute all lightweight, zero-training cross-dataset gate signals once per (sample, view)."""
    dev = next(model.parameters()).device
    layers = get_decoder_layers(model)
    n_layers, kv_mode = iter_kv_layers(base_kv)
    mid_li = max(0, min(n_layers - 1, int(round(0.55 * (n_layers - 1)))))
    lens_li = max(0, min(n_layers - 1, int(round(0.65 * (n_layers - 1)))))
    gset = set(active_gates)

    sig: Dict[str, Any] = {
        "logits_full": None,
        "logits_mid_lens": None,
        "logits_no_hist": None,
        "logits_probe_512": None,
        "logits_nope": None,
        "logits_perm": None,
        "unit_masses": [0.0 for _ in roles.hist_tool_spans],
        "user_mass": 0.0,
        "entity_scores": compute_entity_grounding_scores(roles.last_user_text, roles.hist_tool_texts),
        "intent_cos_sim": 1.0,
    }
    if not roles.hist_tool_spans:
        return sig

    # 1. Single 1-token full-KV decision probe (captures mid_li pre-hook + lens_li post-hook + logits_full)
    cap_mid: List[torch.Tensor] = []
    cap_lens: List[torch.Tensor] = []
    h1 = layers[mid_li].register_forward_pre_hook(lambda _m, inp: cap_mid.append(inp[0][0, -1].detach().float().cpu()) if inp else None)
    h2 = layers[lens_li].register_forward_hook(
        lambda _m, _inp, out: cap_lens.append((out[0] if isinstance(out, tuple) else out)[0, -1].detach().float().cpu())
    )
    kv_p = clone_kv_to_device(base_kv, dev)
    try:
        out_full = model(
            input_ids=torch.tensor([[int(last_id)]], dtype=torch.long, device=dev),
            past_key_values=kv_p,
            use_cache=True,
            logits_to_keep=1,
        )
        sig["logits_full"] = out_full.logits[0, -1].detach().float().cpu()
    finally:
        h1.remove()
        h2.remove()
    
    # G3: Logit Lens at 0.65L (0 extra forward passes!)
    if cap_lens and "g3_logit_lens_layer_conflict" in gset:
        norm, head = model.model.norm,model.lm_head
        if head is not None:
            h_l = cap_lens[-1].to(device=head.weight.device, dtype=head.weight.dtype).view(1, 1, -1)
            if norm is not None:
                h_l = norm(h_l)
            sig["logits_mid_lens"] = head(h_l)[0, -1].detach().float().cpu()

    # G4 / G5 / G9: Exact 1-query mid-layer attention masses (zero O(T^2) memory)
    if cap_mid and (gset & {"g4_tug_of_war_density", "g5_entity_grounding_shield", "g9_attention_concentration"}):
        k_mid = get_k_tensor(kv_p, mid_li, kv_mode)
        _, n_kv, seq_len, head_dim = k_mid.shape
        q_raw = _project_q_for_kv_heads(layers[mid_li], cap_mid[-1], n_kv, head_dim).to(k_mid.device)
        inv_f = rope_theta.to(k_mid.device) if torch.is_tensor(rope_theta) else 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=k_mid.device) / float(head_dim)))
        ang = float(seq_len-1) * inv_f
        emb = torch.cat([ang, ang], dim=-1).view(1, head_dim)
        q_rot = q_raw * torch.cos(emb) + rotate_half(q_raw) * torch.sin(emb)
        logits_att = torch.einsum("hgd,htd->hgt", q_rot.reshape(n_kv,-1,head_dim), k_mid[0].float()) / math.sqrt(float(head_dim))
        probs_att = torch.softmax(logits_att, dim=-1).mean(1)
        sig["unit_masses"] = [float(probs_att[:, s:e].sum(dim=-1).mean().item()) for s, e in roles.hist_tool_spans]
        if roles.last_user_span is not None:
            us, ue = roles.last_user_span
            sig["user_mass"] = float(probs_att[:, us:ue].sum(dim=-1).mean().item())

    free_kv(kv_p)
    del out_full, kv_p
    # Re-render the entire assistant suffix and schema. Never concatenate partial spans.
    if gset & {"g1_low_entropy_prior_conflict", "g10_low_prior_high_lift"}:
        if not no_history_ids:
            raise ValueError("Missing no-history chat template")
        nh_ids=no_history_ids
        if len(nh_ids) >= 2:
            out_nh = model(
                input_ids=torch.tensor([nh_ids], dtype=torch.long, device=dev),
                use_cache=True,
                logits_to_keep=1,
            )
            sig["logits_no_hist"] = out_nh.logits[0, -1].detach().float().cpu()
            del out_nh

    # G2: Mild Perturbation Probe (-512 RoPE)
    if "g2_mild_perturbation_fragility" in gset:
        kv_m = clone_kv_to_device(base_kv, dev)
        apply_rope_delta_inplace(kv_m, [(sp, -512.0) for sp in roles.hist_tool_spans], rope_theta=rope_theta)
        out_m = model(
            input_ids=torch.tensor([[int(last_id)]], dtype=torch.long, device=dev),
            past_key_values=kv_m,
            use_cache=True,
            logits_to_keep=1,
        )
        sig["logits_probe_512"] = out_m.logits[0, -1].detach().float().cpu()
        free_kv(kv_m)
        del out_m

    # G6: Local NoPE-vs-RoPE Agreement (strip low-freq positional recency on historical tool Keys)
    if "g6_rope_vs_nope_agreement" in gset:
        kv_n = clone_kv_to_device(base_kv, dev)
        # Move every historical tool span to a common equidistant anchor (eliminating recency offset)
        anchor = (roles.system_schema_span[1] + 64) if roles.system_schema_span is not None else 64
        sd_nope = [(sp, float(anchor - sp[0])) for sp in roles.hist_tool_spans]
        apply_rope_delta_inplace(kv_n, sd_nope, rope_theta=rope_theta, low_freq_frac=0.50)
        out_n = model(
            input_ids=torch.tensor([[int(last_id)]], dtype=torch.long, device=dev),
            past_key_values=kv_n,
            use_cache=True,
            logits_to_keep=1,
        )
        sig["logits_nope"] = out_n.logits[0, -1].detach().float().cpu()
        free_kv(kv_n)
        del out_n

    # G7: Turn-Order Permutation Symmetry Probe (reverse virtual positions of >=2 historical tool units)
    if "g7_turn_order_permutation" in gset and len(roles.hist_tool_spans) >= 2:
        kv_r = clone_kv_to_device(base_kv, dev)
        starts = [sp[0] for sp in roles.hist_tool_spans]
        rev_starts = list(reversed(starts))
        sd_rev = [(sp, float(rs - sp[0])) for sp, rs in zip(roles.hist_tool_spans, rev_starts)]
        apply_rope_delta_inplace(kv_r, sd_rev, rope_theta=rope_theta)
        out_r = model(
            input_ids=torch.tensor([[int(last_id)]], dtype=torch.long, device=dev),
            past_key_values=kv_r,
            use_cache=True,
            logits_to_keep=1,
        )
        sig["logits_perm"] = out_r.logits[0, -1].detach().float().cpu()
        free_kv(kv_r)
        del out_r

    # G8: Intent-Shift Cosine Similarity in model's own embedding space (0 forward passes!)
    if "g8_intent_shift_archiving" in gset and roles.last_user_span is not None and roles.prev_user_spans:
        emb_layer = model.get_input_embeddings()
        if emb_layer is not None:
            us, ue = roles.last_user_span
            u_cur_ids = torch.tensor(prefix_ids[us:ue], dtype=torch.long, device=emb_layer.weight.device)
            if u_cur_ids.numel() > 0:
                v_cur = emb_layer(u_cur_ids).float().mean(dim=0)
                ref_span = roles.prev_user_spans[-1] if roles.prev_user_spans else roles.hist_tool_spans[-1]
                ps, pe = ref_span
                u_prev_ids = torch.tensor(prefix_ids[ps:pe], dtype=torch.long, device=emb_layer.weight.device)
                if u_prev_ids.numel() > 0:
                    v_prev = emb_layer(u_prev_ids).float().mean(dim=0)
                    sig["intent_cos_sim"] = float(F.cosine_similarity(v_cur.view(1, -1), v_prev.view(1, -1)).item())

    return sig


# ---------------------------------------------------------------------------
# Gate Decision Logic for All 10 Cross-Dataset Gates (G1–G10)
# ---------------------------------------------------------------------------
def evaluate_gate_decision(
    gate_name: str,
    roles: CrossDatasetRoles,
    sig: Dict[str, Any],
) -> Tuple[List[Tuple[Tuple[int, int], float]], bool, Dict[str, float]]:
    """Return ([(span, weight_in_0_1), ...], triggered, debug_metrics)."""
    spans = roles.hist_tool_spans
    n_u = len(spans)
    if gate_name == "vanilla" or n_u == 0:
        return [], False, {}

    lf = sig.get("logits_full")
    lnh = sig.get("logits_no_hist")

    if gate_name == "g1_low_entropy_prior_conflict":
        if lf is None or lnh is None:
            return [], False, {}
        top_full = int(lf.argmax().item())
        top_nh = int(lnh.argmax().item())
        h_nh = shannon_entropy(lnh)
        # Low entropy threshold (1.5 nats ~ strong confidence on prior) protects referential turns!
        triggered = (top_full != top_nh) and (h_nh <= 1.50)
        weights = [(sp, 1.0) for sp in spans] if triggered else []
        return weights, triggered, {"prior_entropy": round(h_nh, 3), "conflict": float(top_full != top_nh)}

    if gate_name == "g2_mild_perturbation_fragility":
        lm = sig.get("logits_probe_512")
        if lf is None or lm is None:
            return [], False, {}
        js = js_divergence(lf, lm)
        # Only activate when mild -512 shift causes non-trivial distribution tremor (js > 0.04)
        if js <= 0.04:
            return [], False, {"js_512": round(js, 4)}
        w = math.tanh(4.0 * js)
        return [(sp, w) for sp in spans], True, {"js_512": round(js, 4), "w": round(w, 3)}

    if gate_name == "g3_logit_lens_layer_conflict":
        ll = sig.get("logits_mid_lens")
        if lf is None or ll is None:
            return [], False, {}
        js = js_divergence(ll, lf)
        top_diff = int(ll.argmax().item()) != int(lf.argmax().item())
        triggered = top_diff and (js > 0.12)
        w = min(1.0, js / 0.35) if triggered else 0.0
        return ([(sp, w) for sp in spans] if triggered else []), triggered, {"js_lens": round(js, 4)}

    if gate_name == "g4_tug_of_war_density":
        masses = list(sig.get("unit_masses", []))
        u_mass = float(sig.get("user_mass", 0.0))
        u_len = (roles.last_user_span[1] - roles.last_user_span[0]) if roles.last_user_span else 16
        u_dens = (u_mass + 1e-4) / math.log(1.0 + max(1, u_len))
        sw: List[Tuple[Tuple[int, int], float]] = []
        max_r = 0.0
        for sp, m in zip(spans, masses):
            h_dens = m / math.log(1.0 + max(1, sp[1] - sp[0]))
            r = h_dens / max(1e-6, u_dens)
            max_r = max(max_r, r)
            if r > 1.0:
                w = min(1.0, (r - 1.0) / 1.5)
                if w > 0.05:
                    sw.append((sp, w))
        return sw, len(sw) > 0, {"max_density_ratio": round(max_r, 3)}

    if gate_name == "g5_entity_grounding_shield":
        ent = list(sig.get("entity_scores", []))
        masses = list(sig.get("unit_masses", []))
        sw = []
        for sp, g_i, m_i in zip(spans, ent, masses):
            # Shield entity-grounded units (g_i >= 0.25 -> strictly 0 aging)
            if g_i >= 0.25:
                continue
            if m_i > 0.08:
                w = min(1.0, (1.0 - g_i) * min(1.0, m_i / 0.25))
                sw.append((sp, w))
        return sw, len(sw) > 0, {"min_ent": round(min(ent), 3) if ent else 0.0}

    if gate_name == "g6_rope_vs_nope_agreement":
        ln = sig.get("logits_nope")
        if lf is None or ln is None:
            return [], False, {}
        conflict = int(lf.argmax().item()) != int(ln.argmax().item())
        js = js_divergence(lf, ln)
        triggered = conflict and (js > 0.03)
        return ([(sp, 1.0) for sp in spans] if triggered else []), triggered, {"js_nope": round(js, 4)}

    if gate_name == "g7_turn_order_permutation":
        lp = sig.get("logits_perm")
        if lf is None or lp is None:
            return [], False, {}
        js = js_divergence(lf, lp)
        triggered = js > 0.05
        w = min(1.0, math.tanh(4.0 * js)) if triggered else 0.0
        return ([(sp, w) for sp in spans] if triggered else []), triggered, {"js_perm": round(js, 4)}

    if gate_name == "g8_intent_shift_archiving":
        cos_s = float(sig.get("intent_cos_sim", 1.0))
        # Low cosine (< 0.55) indicates topic/intent shift -> archive previous tool turns
        if cos_s >= 0.55:
            return [], False, {"intent_cos": round(cos_s, 3)}
        w = min(1.0, (0.55 - cos_s) / 0.35)
        return [(sp, w) for sp in spans], True, {"intent_cos": round(cos_s, 3), "w": round(w, 3)}

    if gate_name == "g9_attention_concentration":
        masses = list(sig.get("unit_masses", []))
        if n_u < 2:
            return [], False, {}
        total = sum(masses)
        if total <= 1e-6:
            return [], False, {}
        probs = [m / total for m in masses]
        h_hist = -sum(p * math.log(max(1e-12, p)) for p in probs)
        conc = 1.0 - (h_hist / math.log(float(n_u)))
        if conc <= 0.35:
            return [], False, {"conc": round(conc, 3)}
        # Age ONLY the monopolizing unit(s) (especially trailing ones)
        max_idx = int(max(range(n_u), key=lambda i: probs[i]))
        w = min(1.0, (conc - 0.35) / 0.45)
        return [(spans[max_idx], w)], True, {"conc": round(conc, 3), "monopoly_idx": float(max_idx)}

    if gate_name == "g10_low_prior_high_lift":
        if lf is None or lnh is None:
            return [], False, {}
        p_full = F.softmax(lf.float(), dim=-1)
        p_nh = F.softmax(lnh.float(), dim=-1)
        y1 = int(p_full.argmax().item())
        pf1 = float(p_full[y1].item())
        pnh1 = float(p_nh[y1].item())
        lift = pf1 / (pnh1 + 1e-6)
        ent = list(sig.get("entity_scores", []))
        if pnh1 < 0.08 and lift > 5.0:
            # Respect entity shield: only age ungrounded tool units
            sw = [(sp, 1.0) for sp, g_i in zip(spans, ent) if g_i < 0.25]
            return sw, len(sw) > 0, {"p_nh": round(pnh1, 4), "lift": round(min(lift, 999.0), 1)}
        return [], False, {"p_nh": round(pnh1, 4), "lift": round(min(lift, 999.0), 1)}

    raise ValueError(f"Unknown gate: {gate_name}")


@torch.no_grad()
def execute_gated_decode(
    gate_name: str,
    model: Any,
    tokenizer: Any,
    base_kv: Any,
    last_id: int,
    roles: CrossDatasetRoles,
    sig: Dict[str, Any],
    *,
    actuator: str = "d5_neg4096",
    rope_theta: float = 1000000.0,
    max_new_tokens: int = 256,
    vanilla_text: Optional[str] = None,
) -> Tuple[str, bool, Dict[str, float]]:
    dev = next(model.parameters()).device
    sw, triggered, dbg = evaluate_gate_decision(gate_name, roles, sig)
    sw=[(span,w) for span,w in sw if w>0.02]
    if not triggered or not sw:
        if vanilla_text is not None:
            return vanilla_text, False, dbg
        kv_c = clone_kv_to_device(base_kv, dev)
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, False, dbg

    kv_c = clone_kv_to_device(base_kv, dev)
    apply_actuator_inplace(kv_c, sw, actuator=actuator, rope_theta=rope_theta)
    txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
    free_kv(kv_c)
    return txt, True, dbg

def signals(model,tok,msgs,tools,base,prefix,last,gates,theta,spans):
    from run_contextpollute_dual_gate_probe import compute_message_token_spans
    roles=segment_cross_dataset_roles(msgs,spans,len(prefix))
    prior=None
    if roles.hist_tool_spans and set(gates)&{ALL_GATES[0],ALL_GATES[-1]}:
        cut=max(i for i,m in enumerate(msgs) if m.get("role")=="user")
        prior,_=compute_message_token_spans(tok,[m for m in msgs[:cut] if m.get("role")=="system"]+msgs[cut:],tools or None,max_length=0)
    sig=compute_shared_gate_signals(model,base,prefix,last,roles,active_gates=gates,
                                   rope_theta=theta,no_history_ids=prior)
    for val in sig.values():
        if torch.is_tensor(val) and not torch.isfinite(val).all():
            raise ValueError("Invalid gate logits")
    return roles,sig
