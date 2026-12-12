#!/usr/bin/env python3
"""Shared Core Primitives for ContextPollute v16 Surgical RoPE Suite (Plans 1, 2, 6, 7).

Provides:
  - Exact KV-cache management (`free_kv`, `offload_kv_to_cpu`, `clone_kv_to_device`)
  - Exact in-place per-(layer, kv_head) differential RoPE rotation `apply_head_weighted_rope_inplace`
  - Exact post-RoPE Query extraction (handling Qwen3 `q_norm` & GQA) + Clean-KL & A_poll evaluation
  - Token Trie (`ToolNameTokenTrie`) for Decision-Point RoPE Intervention (Plan 1)
  - Streaming JSON Phase Detector (`ToolCallPhaseDetector`) for Prefix Replay (Plan 2)
  - Official ContextPollute `BehMac / ToolAcc / Arg|Tool / Error-Decomp` summarizer helpers
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_ARG_PHASE_RE = re.compile(r'"(?:arguments|parameters)"\s*:\s*\{', re.IGNORECASE)
_NAME_OPEN_RE = re.compile(r'"name"\s*:\s*"', re.IGNORECASE)


# =============================================================================
# KV-Cache & RoPE Low-Level Primitives
# =============================================================================
def iter_kv_layers(kv: Any) -> Tuple[int, str]:
    if hasattr(kv, "layers"):
        return len(kv.layers), "layers"
    if hasattr(kv, "key_cache"):
        return len(kv.key_cache), "dynamic"
    return len(kv), "tuple"


def get_k_tensor(kv: Any, li: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return kv.layers[li].keys
    if mode == "dynamic":
        return kv.key_cache[li]
    return kv[li][0]


def get_v_tensor(kv: Any, li: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return kv.layers[li].values
    if mode == "dynamic":
        return kv.value_cache[li]
    return kv[li][1]


def free_kv(cache_obj: Any) -> None:
    if cache_obj is not None:
        if hasattr(cache_obj, "layers"):
            for ly in cache_obj.layers:
                ly.keys = None
                ly.values = None
        elif hasattr(cache_obj, "key_cache"):
            cache_obj.key_cache.clear()
            cache_obj.value_cache.clear()
    del cache_obj
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def offload_kv_to_cpu(cache_obj: Any) -> Any:
    if hasattr(cache_obj, "layers"):
        for ly in cache_obj.layers:
            if ly.keys is not None:
                ly.keys = ly.keys.detach().cpu()
                ly.values = ly.values.detach().cpu()
    elif hasattr(cache_obj, "key_cache"):
        for i in range(len(cache_obj.key_cache)):
            cache_obj.key_cache[i] = cache_obj.key_cache[i].detach().cpu()
            cache_obj.value_cache[i] = cache_obj.value_cache[i].detach().cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache_obj


def clone_kv_to_device(src: Any, device: torch.device, clone_fn: Any) -> Any:
    dst = clone_fn(src)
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
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def collect_eos_ids(tok: Any) -> Set[int]:
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    return eos_ids


def get_inv_freq(head_dim: int, rope_theta: float = 1000000.0, model: Any = None) -> torch.Tensor:
    if model is not None:
        base_m = getattr(model, "model", model)
        rot = getattr(base_m, "rotary_emb", None)
        if rot is not None and hasattr(rot, "inv_freq") and rot.inv_freq is not None:
            return rot.inv_freq.detach().to(dtype=torch.float32, device="cpu").clone()
    return 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))


def apply_rope_1d(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    freqs = positions.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * inv_freq.to(device=x.device).unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    while emb.ndim < xf.ndim:
        emb = emb.unsqueeze(0)
    out = xf * torch.cos(emb) + rotate_half(xf) * torch.sin(emb)
    return out.to(orig_dtype)


@torch.no_grad()
def apply_head_weighted_rope_inplace(
    past_key_values: Any,
    spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = -4096.0,
    inv_freq: Optional[torch.Tensor] = None,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    head_weights: Optional[torch.Tensor] = None,   # [n_layers, n_kv_heads] in [0, 1]
    use_soft_prob: bool = True,
) -> None:
    """In-place exact fp32-computed RoPE rotation with optional per-(layer, kv_head) weights w_{l,h} in [0, 1].

    Implements K'_{i,l,h} = R(delta_pos * p_i * w_{l,h}) K_{i,l,h}.
    """
    if not spans or abs(float(delta_pos)) < 1e-6:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    l0 = int(n_layers * start_layer_frac) if head_weights is None else 0
    head_dim = get_k_tensor(past_key_values, min(l0, n_layers - 1), mode).shape[-1]
    freqs_cpu = get_inv_freq(head_dim, rope_theta) if inv_freq is None else inv_freq.detach().float().cpu()

    for li in range(l0, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        n_kv, seq_len = kt.shape[1], kt.shape[2]
        freqs_dev = freqs_cpu.to(device=kt.device)  # [half]

        if head_weights is not None:
            w_l = head_weights[li].to(device=kt.device, dtype=torch.float32)  # [n_kv]
            if float(w_l.abs().max().item()) < 1e-6:
                continue
        else:
            w_l = None

        for (ts, te), prob in spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s >= e:
                continue
            base_shift = float(delta_pos) * (float(prob) if use_soft_prob else 1.0)
            if abs(base_shift) < 1e-6:
                continue
            k_seg = kt[:, :, s:e, :].float()  # [1, n_kv, len, D]
            if w_l is None:
                angles = base_shift * freqs_dev  # [half]
                emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
            else:
                # Per-KV-head continuous rotation angle: [1, n_kv, 1, D]
                angles = (base_shift * w_l).unsqueeze(-1) * freqs_dev.unsqueeze(0)  # [n_kv, half]
                emb = torch.cat([angles, angles], dim=-1).view(1, n_kv, 1, head_dim)
            cos_v, sin_v = torch.cos(emb), torch.sin(emb)
            k_rot = k_seg * cos_v + rotate_half(k_seg) * sin_v
            kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))


# =============================================================================
# Exact Post-RoPE Query Capture & Attention/Clean-KL Analytics (Plans 6 & 7)
# =============================================================================
@torch.no_grad()
def capture_query_states_per_layer(
    model: Any,
    dec_layers: Sequence[Any],
    last_token_id: int,
    prefix_cache: Any,
    prefix_len: int,
    inv_freq: torch.Tensor,
    clone_fn: Any,
) -> Dict[int, torch.Tensor]:
    """Capture exact post-RoPE query tensor [1, n_q_heads, 1, head_dim] (float32) at every layer."""
    dev = model.device
    q_by_layer: Dict[int, torch.Tensor] = {}
    handles = []
    for li, layer in enumerate(dec_layers):
        ln_mod = getattr(layer, "input_layernorm", None)
        attn = getattr(layer, "self_attn", None)
        if ln_mod is None or attn is None:
            continue

        def _mk(idx: int, attn_mod: Any):
            def _h(_m, _inp, out):
                q = attn_mod.q_proj(out)
                n_qh = getattr(attn_mod, "num_heads", getattr(model.config, "num_attention_heads"))
                hd = q.shape[-1] // n_qh
                q = q.view(1, 1, n_qh, hd)
                q_norm = getattr(attn_mod, "q_norm", None)
                if q_norm is not None:
                    q = q_norm(q)
                q = q.transpose(1, 2)
                pos_t = torch.tensor([float(prefix_len)], dtype=torch.float32, device=q.device)
                q_by_layer[idx] = apply_rope_1d(q, pos_t, inv_freq).detach().float().cpu()
            return _h
        handles.append(ln_mod.register_forward_hook(_mk(li, attn)))

    c_tmp = clone_kv_to_device(prefix_cache, dev, clone_fn)
    try:
        with torch.inference_mode():
            model(
                input_ids=torch.tensor([[last_token_id]], dtype=torch.long, device=dev),
                past_key_values=c_tmp,
                use_cache=False,
                logits_to_keep=1,
            )
    finally:
        for h in handles:
            h.remove()
        free_kv(c_tmp)
    return q_by_layer


def repeat_kv_heads(k: torch.Tensor, n_q_heads: int) -> torch.Tensor:
    n_kv = k.shape[1]
    if n_kv == n_q_heads:
        return k
    return k.repeat_interleave(n_q_heads // n_kv, dim=1)


def compute_poll_mass_and_clean_kl(
    q_by_layer: Dict[int, torch.Tensor],
    kv_ref: Any,
    kv_mod: Any,
    poll_mask: torch.Tensor,
    clean_mask: torch.Tensor,
    start_layer: int,
    *, q_mod: Optional[Dict[int, torch.Tensor]] = None,
) -> Tuple[float, float]:
    """Compute mean A_poll(Delta) and renormalized Clean-History KL(P_clean^Delta || P_clean^0)."""
    n_layers, mode = iter_kv_layers(kv_ref)
    eps = 1e-9
    ap_vals, kl_vals = [], []
    pm = poll_mask
    cm = clean_mask
    has_clean = bool(cm.any())

    for li in range(start_layer, n_layers):
        qf = q_by_layer[li].float()
        n_qh, hd = qf.shape[1], qf.shape[-1]
        scale = 1.0 / math.sqrt(float(hd))

        def prefix_attention(cache, query):
            keys = get_k_tensor(cache, li, mode)
            device = keys.device
            kv_heads = keys.shape[1]
            queries = query.to(device=device, dtype=torch.float32).reshape(1, kv_heads, n_qh // kv_heads, hd)
            logits = torch.matmul(queries, keys.float().transpose(-2, -1)) * scale
            return logits.reshape(n_qh, keys.shape[2]).softmax(dim=-1).cpu()

        p_ref = prefix_attention(kv_ref, qf)
        p_mod = prefix_attention(kv_mod, q_mod[li] if q_mod is not None else qf)

        if bool(pm.any()):
            ap_vals.append(float(p_mod[:, pm].sum(dim=-1).mean().item()))
        if has_clean:
            pr_c = p_ref[:, cm]
            pm_c = p_mod[:, cm]
            pr_c = (pr_c + eps) / (pr_c.sum(dim=-1, keepdim=True) + eps * pr_c.shape[-1])
            pm_c = (pm_c + eps) / (pm_c.sum(dim=-1, keepdim=True) + eps * pm_c.shape[-1])
            # D_KL(P_clean^Delta || P_clean^0)
            kl = (pm_c * (torch.log(pm_c) - torch.log(pr_c))).sum(dim=-1).mean().item()
            kl_vals.append(max(0.0, float(kl)))

    return (
        float(np.mean(ap_vals)) if ap_vals else 0.0,
        float(np.mean(kl_vals)) if kl_vals else 0.0,
    )


# =============================================================================
# Plan 1: Token Trie over Candidate Tool Names
# =============================================================================
class _TrieNode:
    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: Dict[int, "_TrieNode"] = {}
        self.is_end: bool = False


class ToolNameTokenTrie:
    """Prefix Trie over tokenized candidate tool names for Decision-Point RoPE Intervention (Plan 1)."""

    def __init__(self, tool_token_seqs: Sequence[Sequence[int]]) -> None:
        self.root = _TrieNode()
        self.prefix_nodes = {"": self.root}
        self.closing_ids = ()
        self.n_tools = 0
        for seq in tool_token_seqs:
            if not seq:
                continue
            node = self.root
            for tid in seq:
                tid_i = int(tid)
                if tid_i not in node.children:
                    node.children[tid_i] = _TrieNode()
                node = node.children[tid_i]
            node.is_end = True
            self.n_tools += 1

    @classmethod
    def from_tools_and_tokenizer(cls, tools: Any, tok: Any) -> "ToolNameTokenTrie":
        """Extract candidate tool names from schema list and tokenize in `"name": "<tool>"` context."""
        names: List[str] = []
        if isinstance(tools, list):
            for t in tools:
                if isinstance(t, dict):
                    fn = t.get("function", t)
                    if isinstance(fn, dict) and fn.get("name"):
                        names.append(str(fn["name"]))
                elif isinstance(t, str) and t.strip():
                    names.append(t.strip())
        # Deduplicate while preserving order
        names = list(dict.fromkeys(names))
        seqs: List[List[int]] = []
        prefix_str = '{"name": "'
        pref_ids = tok.encode(prefix_str, add_special_tokens=False)
        for nm in names:
            full_ids = tok.encode(prefix_str + nm, add_special_tokens=False)
            if len(full_ids) > len(pref_ids) and full_ids[: len(pref_ids)] == pref_ids:
                seqs.append(full_ids[len(pref_ids) :])
            else:
                seqs.append(tok.encode(nm, add_special_tokens=False))
        trie = cls(seqs)
        for seq in seqs:
            node = trie.root
            for i, tid in enumerate(seq):
                node = node.children[tid]
                trie.prefix_nodes[tok.decode(seq[:i + 1], skip_special_tokens=False)] = node
        trie.closing_ids = _closing_tokens(tok)
        return trie

    def allowed_next(self, node: Optional[_TrieNode]) -> List[int]:
        if node is None:
            return []
        return list(node.children) + (list(self.closing_ids) if node.is_end else [])

    def step(self, node: Optional[_TrieNode], token_id: int) -> Optional[_TrieNode]:
        if node is None:
            return None
        return node.children.get(int(token_id), None)

    def is_branching(self, node: Optional[_TrieNode]) -> bool:
        return node is not None and len(node.children) + int(node.is_end) > 1


@lru_cache(maxsize=4)
def _closing_tokens(tok):
    # Qwen BPE can merge the closing quote with a comma or a newline.
    candidates = {i for token, i in tok.get_vocab().items() if token.startswith('"')}
    candidates.update(tok.encode('"', add_special_tokens=False))
    return tuple(sorted(i for i in candidates if tok.decode([i], skip_special_tokens=False).startswith('"')))


# =============================================================================
# Plan 1 & Plan 2: Streaming Phase Detectors
# =============================================================================
class ToolNameEntryDetector:
    """Detects when `"name": "` has just been emitted so Plan 1 enters the Token Trie."""

    def __init__(self) -> None:
        self.buf = ""
        self.entered = False
        self.name_prefix = ""

    def feed(self, piece: str) -> bool:
        if self.entered:
            return False
        self.buf += piece
        match = _NAME_OPEN_RE.search(self.buf)
        if match is not None:
            self.name_prefix = self.buf[match.end():]
            self.entered = True
            return True
        return False


class ArgPhaseDetector:
    """Detects when `"arguments": {` (or `"parameters": {`) has just been emitted."""

    def __init__(self) -> None:
        self.buf = ""
        self.triggered = False

    def feed(self, piece: str) -> bool:
        if self.triggered:
            return False
        self.buf += piece
        if _ARG_PHASE_RE.search(self.buf) is not None:
            self.triggered = True
            return True
        return False


# =============================================================================
# Shared Metrics & Paired Bootstrap Helpers
# =============================================================================
def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(a)
    diff = a.astype(np.float64) - b.astype(np.float64)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1) * 100.0
    return {
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_low_pp": round(float(np.percentile(means, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(means, 97.5)), 2),
        "wins": int(((a == 1) & (b == 0)).sum()),
        "losses": int(((a == 0) & (b == 1)).sum()),
    }


def error_decomp(evs_base: Sequence[Dict[str, Any]], evs_arm: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    tool_fix = arg_fix = tool_harm = arg_harm = 0
    for eb, ea in zip(evs_base, evs_arm):
        b_ok = bool(eb["behavior_correct"])
        a_ok = bool(ea["behavior_correct"])
        if a_ok and not b_ok:
            if not bool(eb.get("tool_name_correct", False)):
                tool_fix += 1
            else:
                arg_fix += 1
        elif b_ok and not a_ok:
            if not bool(ea.get("tool_name_correct", False)):
                tool_harm += 1
            else:
                arg_harm += 1
    return {"tool_fix": tool_fix, "arg_fix": arg_fix, "tool_harm": tool_harm, "arg_harm": arg_harm}


PLAN_ARMS = {
    "p1": ("vanilla", "vanilla_trie_constrained", "d5_full_horizon", "p1_decision_point_only", "p1_decision_point_trie", "p1_random_k_steps_control"),
    "p2": ("vanilla", "d5_full", "v15_inplace_restore", "p2_prefix_replay", "p2_prefix_replay_half_d5"),
    "p6": ("vanilla", "d5_uniform", "p6_head_routed_continuous", "p6_head_routed_top30", "p6_entity_heads_only_ctrl"),
    "p7": ("vanilla", "d5_fixed_4096", "p7_min_int_tau50", "p7_min_int_tau30", "p7_min_delta_unconstrained"),
}


def print_dual_view_summary(plan, rows, args):
    from pathlib import Path
    import json
    import sys
    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    from run_contextpollute_gated_eval import load_official_metrics
    metrics = load_official_metrics(Path(args.repo_root))
    source = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    source = source[:args.max_samples] if args.max_samples > 0 else source
    ids = [r["id"] for r in source]
    by_id = {r["sample_id"]: r for r in rows}
    if not ids or len(set(ids)) != len(ids) or len(rows) != len(by_id) or set(by_id) != set(ids):
        raise ValueError("Missing, duplicate or unexpected sample IDs")
    views = [v.strip() for v in args.views.split(",")]
    if not views or set(views) - {"clean", "polluted"} or len(set(views)) != len(views):
        raise ValueError(f"Invalid views: {views}")
    arms = PLAN_ARMS[plan]
    if any(set(r["views"]) != set(views) or any(set(v["arms"]) != set(arms) for v in r["views"].values()) for r in rows):
        raise ValueError("Incomplete or unexpected arms/views")
    report = {"plan": plan, "n": len(ids), "views": {}}
    for view in views:
        vr = [by_id[i]["views"][view] for i in ids]
        base = [r["arms"]["vanilla"]["eval"] for r in vr]
        section = {"triggered_n": sum(r["n_spans"] > 0 for r in vr), "arms": {}}
        report["views"][view] = section
        for arm in arms:
            ar = [r["arms"][arm] for r in vr]
            es = [r["eval"] for r in ar]
            m = metrics._metrics_for_subset(es)
            result = {k: m.get(k) for k in ("behavior_acc_macro", "behavior_acc_micro", "decision_acc",
                      "tool_name_acc_on_call", "call_n", "correct_name_n", "arg_exact_match_on_correct_name",
                      "arg_f1_on_call_correct_name", "param_values_acc_on_correct_name")}
            f1 = [e["arg_f1"] for e in es if e["arg_f1"] is not None]
            result["arg_f1_on_gold_call"] = float(np.mean(f1)) if f1 else None
            result["latency_ms"] = float(np.mean([r["latency_ms"] for r in ar]))
            if arm != "vanilla":
                hits = lambda xs: np.array([e["behavior_correct"] for e in xs], dtype=int)
                result["paired_micro_vs_vanilla"] = paired_bootstrap(hits(es), hits(base))
                call_pairs = [(b, e) for b, e in zip(base, es) if e["tool_name_correct"] is not None]
                result["call_errors"] = error_decomp([b for b, _ in call_pairs], [e for _, e in call_pairs])
            section["arms"][arm] = result
            print(f"{view:8s} {arm:28s} N={len(ids)} BehMac={m['behavior_acc_macro']:.2%}")
    Path(args.out).with_suffix(".summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
