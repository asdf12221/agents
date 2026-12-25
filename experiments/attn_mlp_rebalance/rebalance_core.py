"""Core mechanistic hooks and principled interventions for Attention-MLP Opposition Rebalancing.

Implements:
  1. Architecture-agnostic Transformer layer/module resolution (Qwen2/3, Llama/Hermes, Gemma2, Mistral, etc.).
  2. Stage 1: AttnMLPLogitProbe — records layerwise Attention & MLP residual writes,
     cosine similarity cos(dAttn, dMLP), opposition ratio, and Logit-Lens projections
     a_l = <dAttn, d>, m_l = <dMLP, d>.
  3. Stage 2/3: AttnMLPRebalanceController — zero-extra-forward, format-free runtime hooks:
       - vanilla
       - opp_damping          : dMLP' = dMLP - gamma * max(0, -<dMLP, u_attn>) * u_attn
       - uniform_mlp_damping  : dMLP' = (1 - alpha) * dMLP
       - random_dir_control   : equal-RMS orthogonal random direction control
       - reverse_sign_control : dMLP' = dMLP + gamma * max(0, -<dMLP, u_attn>) * u_attn
       - attn_boost           : dAttn' = (1 + beta) * dAttn
  4. Hard KV Mask helper for direct comparison against naive event deletion/masking.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Architecture-agnostic module accessors
# ---------------------------------------------------------------------------
def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer list across HuggingFace causal LM architectures."""
    for path in (
        ("model", "layers"),            # Qwen2, Qwen3, Llama, Hermes, Mistral, Gemma2, Phi3
        ("model", "decoder", "layers"), # OPT / Bart-style
        ("transformer", "h"),           # GPT-2 / Qwen1
        ("gpt_neox", "layers"),         # Pythia / GPT-NeoX
        ("layers",),                    # Mock / bare decoder
    ):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            return cur
    raise ValueError(f"Could not locate transformer layers on model type {type(model).__name__}")


def get_attn_module(layer: nn.Module) -> nn.Module:
    for attr in ("self_attn", "attn", "attention"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    raise ValueError(f"Could not locate attention submodule on layer {type(layer).__name__}")


def get_mlp_module(layer: nn.Module) -> nn.Module:
    for attr in ("mlp", "feed_forward", "ffn"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    raise ValueError(f"Could not locate MLP submodule on layer {type(layer).__name__}")


def get_lm_head_weight(model: nn.Module) -> torch.Tensor:
    """Return unembedding matrix W_U of shape [vocab_size, hidden_size]."""
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        return model.lm_head.weight
    if hasattr(model, "get_output_embeddings"):
        emb = model.get_output_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight
    if hasattr(model, "embed_out") and hasattr(model.embed_out, "weight"):
        return model.embed_out.weight
    raise ValueError(f"Could not locate lm_head weight on model type {type(model).__name__}")


def _extract_primary_tensor(output: Any) -> Tuple[torch.Tensor, bool, Any]:
    """Unpack module forward output (either Tensor or tuple(Tensor, ...))."""
    if isinstance(output, tuple):
        return output[0], True, output
    return output, False, output


def _repack_output(new_tensor: torch.Tensor, is_tuple: bool, orig_output: Any) -> Any:
    if not is_tuple:
        return new_tensor
    return (new_tensor,) + tuple(orig_output[1:])


# ---------------------------------------------------------------------------
# Stage 1: Layerwise Attention-MLP Opposition Probe
# ---------------------------------------------------------------------------
@dataclass
class LayerProbeSnapshot:
    n_layers: int
    cos_attn_mlp: np.ndarray        # [L]
    opp_ratio: np.ndarray           # [L] max(0, -<m, u_a>) / ||m||
    norm_attn: np.ndarray           # [L]
    norm_mlp: np.ndarray            # [L]
    a_proj: Optional[np.ndarray] = None  # [L] <dAttn, d>
    m_proj: Optional[np.ndarray] = None  # [L] <dMLP, d>


class AttnMLPLogitProbe:
    """Context manager capturing per-layer Attention & MLP writes at the last token."""

    def __init__(self, model: nn.Module, token_index: int = -1) -> None:
        self.model = model
        self.layers = get_transformer_layers(model)
        self.n_layers = len(self.layers)
        self.token_index = int(token_index)
        self._handles: List[Any] = []
        self._attn_writes: Dict[int, torch.Tensor] = {}
        self._mlp_writes: Dict[int, torch.Tensor] = {}

    def clear(self) -> None:
        self._attn_writes.clear()
        self._mlp_writes.clear()

    def __enter__(self) -> "AttnMLPLogitProbe":
        self.clear()
        for li, layer in enumerate(self.layers):
            attn_mod = get_attn_module(layer)
            mlp_mod = get_mlp_module(layer)

            def _make_attn_hook(idx: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    t, _, _ = _extract_primary_tensor(out)
                    # t: [B, T, D] -> take batch 0, target token position
                    self._attn_writes[idx] = t[0, self.token_index, :].detach().float().cpu()
                return _hook

            def _make_mlp_hook(idx: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    t, _, _ = _extract_primary_tensor(out)
                    self._mlp_writes[idx] = t[0, self.token_index, :].detach().float().cpu()
                return _hook

            self._handles.append(attn_mod.register_forward_hook(_make_attn_hook(li)))
            self._handles.append(mlp_mod.register_forward_hook(_make_mlp_hook(li)))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def snapshot(
        self,
        decision_dir: Optional[torch.Tensor] = None,
    ) -> LayerProbeSnapshot:
        """Summarize captured layerwise writes, optionally projected onto decision_dir [D]."""
        L = self.n_layers
        cos_arr = np.zeros(L, dtype=np.float64)
        opp_arr = np.zeros(L, dtype=np.float64)
        na_arr = np.zeros(L, dtype=np.float64)
        nm_arr = np.zeros(L, dtype=np.float64)
        a_proj = np.zeros(L, dtype=np.float64) if decision_dir is not None else None
        m_proj = np.zeros(L, dtype=np.float64) if decision_dir is not None else None

        d_cpu = decision_dir.detach().float().cpu() if decision_dir is not None else None

        for li in range(L):
            a = self._attn_writes.get(li)
            m = self._mlp_writes.get(li)
            if a is None or m is None:
                continue
            na = float(a.norm().item())
            nm = float(m.norm().item())
            na_arr[li] = na
            nm_arr[li] = nm
            dot = float(torch.dot(a, m).item())
            cos_arr[li] = dot / (na * nm + 1e-12)
            # Fraction of MLP norm directly opposing u_attn = a / ||a||
            opp_mag = max(0.0, -dot / (na + 1e-12))
            opp_arr[li] = opp_mag / (nm + 1e-12)
            if d_cpu is not None and a_proj is not None and m_proj is not None:
                a_proj[li] = float(torch.dot(a, d_cpu).item())
                m_proj[li] = float(torch.dot(m, d_cpu).item())

        return LayerProbeSnapshot(
            n_layers=L,
            cos_attn_mlp=cos_arr,
            opp_ratio=opp_arr,
            norm_attn=na_arr,
            norm_mlp=nm_arr,
            a_proj=a_proj,
            m_proj=m_proj,
        )


def compute_decision_direction(
    model: nn.Module,
    clean_token_id: int,
    polluted_token_id: int,
    *,
    normalize: bool = False,
) -> torch.Tensor:
    """Compute unembedding decision direction d = W_U[y_clean] - W_U[y_polluted]."""
    w_u = get_lm_head_weight(model)
    d = (w_u[int(clean_token_id)].detach().float() - w_u[int(polluted_token_id)].detach().float()).cpu()
    if normalize:
        d = d / (d.norm() + 1e-12)
    return d


# ---------------------------------------------------------------------------
# Stage 2/3: Principled Attention-MLP Rebalancing Controller
# ---------------------------------------------------------------------------
VALID_MODES = (
    "vanilla",
    "opp_damping",
    "uniform_mlp_damping",
    "random_dir_control",
    "reverse_sign_control",
    "attn_boost",
)


@dataclass
class RebalanceConfig:
    mode: str = "opp_damping"
    start_layer_frac: float = 0.65
    end_layer_frac: float = 1.00
    gamma: float = 1.0              # for opp_damping / random_dir_control / reverse_sign_control
    alpha: float = 0.30             # for uniform_mlp_damping: (1 - alpha) * dMLP
    beta: float = 0.30              # for attn_boost: (1 + beta) * dAttn
    min_opp_cos: float = 0.0        # activate opp_damping only if cos(a, m) < -min_opp_cos
    apply_scope: str = "last_and_decode"  # "all_tokens" | "last_and_decode" | "decode_only"
    seed: int = 42


@dataclass
class RebalanceStats:
    total_hooks_fired: int = 0
    active_tokens: int = 0
    triggered_tokens: int = 0
    sum_opp_mag: float = 0.0
    sum_delta_rms: float = 0.0
    sum_mlp_rms: float = 0.0
    layer_range: Tuple[int, int] = (0, 0)

    def to_dict(self) -> Dict[str, Any]:
        denom = max(1, self.active_tokens)
        return {
            "layer_range": list(self.layer_range),
            "total_hooks_fired": int(self.total_hooks_fired),
            "active_tokens": int(self.active_tokens),
            "triggered_tokens": int(self.triggered_tokens),
            "trigger_rate": float(self.triggered_tokens / denom),
            "mean_opp_mag": float(self.sum_opp_mag / denom),
            "mean_delta_rms": float(self.sum_delta_rms / denom),
            "rel_delta_rms": float(self.sum_delta_rms / (self.sum_mlp_rms + 1e-12)),
        }


class AttnMLPRebalanceController:
    """Zero-extra-forward runtime hook implementing Opposition-Projected MLP Damping & controls."""

    def __init__(self, model: nn.Module, config: RebalanceConfig) -> None:
        if config.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode '{config.mode}'. Valid: {VALID_MODES}")
        self.model = model
        self.config = config
        self.layers = get_transformer_layers(model)
        self.n_layers = len(self.layers)
        self.l_start = max(0, min(self.n_layers, int(math.floor(self.n_layers * config.start_layer_frac))))
        self.l_end = max(self.l_start, min(self.n_layers, int(math.ceil(self.n_layers * config.end_layer_frac))))
        self._handles: List[Any] = []
        self._last_attn: Dict[int, torch.Tensor] = {}
        self._step_counter = 0
        self.stats = RebalanceStats(layer_range=(self.l_start, self.l_end))

    def reset_stats(self) -> None:
        self._last_attn.clear()
        self._step_counter = 0
        self.stats = RebalanceStats(layer_range=(self.l_start, self.l_end))

    def _select_token_slice(self, seq_len: int) -> Optional[slice]:
        scope = self.config.apply_scope
        if scope == "all_tokens":
            return slice(0, seq_len)
        if scope == "decode_only":
            return slice(0, 1) if seq_len == 1 else None
        # default: "last_and_decode" -> during prefill (T > 1) touch only the last decision token;
        # during incremental decoding (T == 1) touch the generated token.
        return slice(seq_len - 1, seq_len)

    def _random_orth_unit(
        self,
        u_attn: torch.Tensor,
        layer_idx: int,
        step_idx: int,
    ) -> torch.Tensor:
        """Deterministic unit vector orthogonal to u_attn (same shape [B, T_sel, D])."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(self.config.seed) * 100003 + layer_idx * 997 + step_idx * 31)
        r = torch.randn(u_attn.shape, generator=gen, dtype=torch.float32).to(u_attn.device)
        # Gram-Schmidt orthogonalization against u_attn
        proj = (r * u_attn).sum(dim=-1, keepdim=True) * u_attn
        r_orth = r - proj
        r_orth = r_orth / r_orth.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return r_orth

    def __enter__(self) -> "AttnMLPRebalanceController":
        self.reset_stats()
        mode = self.config.mode
        if mode == "vanilla" or self.l_start >= self.l_end:
            return self

        for li in range(self.l_start, self.l_end):
            layer = self.layers[li]
            attn_mod = get_attn_module(layer)
            mlp_mod = get_mlp_module(layer)

            if mode in ("opp_damping", "random_dir_control", "reverse_sign_control"):
                def _make_attn_capture(idx: int):
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        t, _, _ = _extract_primary_tensor(out)
                        sl = self._select_token_slice(t.shape[1])
                        if sl is not None:
                            self._last_attn[idx] = t[:, sl, :].detach()
                    return _hook

                def _make_mlp_intervene(idx: int):
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                        t, is_tup, orig = _extract_primary_tensor(out)
                        sl = self._select_token_slice(t.shape[1])
                        if sl is None or idx not in self._last_attn:
                            return out

                        a_sel = self._last_attn.pop(idx)
                        m_sel = t[:, sl, :]
                        if a_sel.shape != m_sel.shape:
                            return out

                        orig_dtype = m_sel.dtype
                        a_f = a_sel.float()
                        m_f = m_sel.float()

                        a_norm = a_f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        m_norm = m_f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        u_a = a_f / a_norm

                        dot_u = (m_f * u_a).sum(dim=-1, keepdim=True)  # <dMLP, u_attn>
                        cos_am = dot_u / m_norm

                        # Opposition magnitude: positive only when MLP opposes Attention beyond min_opp_cos
                        opp_mag = torch.clamp(-dot_u, min=0.0)
                        if self.config.min_opp_cos > 0.0:
                            gate = (cos_am < -float(self.config.min_opp_cos)).to(opp_mag.dtype)
                            opp_mag = opp_mag * gate

                        scale = float(self.config.gamma) * opp_mag  # [B, T_sel, 1]

                        # Since dot_u < 0 when opposing, m_parallel = -opp_mag * u_a.
                        # Damping opposition removes m_parallel => delta = +gamma * opp_mag * u_a.
                        if mode == "opp_damping":
                            delta = +scale * u_a
                        elif mode == "reverse_sign_control":
                            delta = -scale * u_a
                        else:  # random_dir_control (strict equal-RMS orthogonal direction)
                            self._step_counter += 1
                            r_orth = self._random_orth_unit(u_a, idx, self._step_counter)
                            delta = +scale * r_orth

                        # Record diagnostics
                        n_tok = int(opp_mag.numel())
                        n_trig = int((opp_mag > 0.0).sum().item())
                        self.stats.total_hooks_fired += 1
                        self.stats.active_tokens += n_tok
                        self.stats.triggered_tokens += n_trig
                        self.stats.sum_opp_mag += float(opp_mag.sum().item())
                        self.stats.sum_delta_rms += float(delta.norm(dim=-1).sum().item())
                        self.stats.sum_mlp_rms += float(m_norm.sum().item())

                        if n_trig == 0:
                            return out

                        t_new = t.clone()
                        t_new[:, sl, :] = (m_f + delta).to(orig_dtype)
                        return _repack_output(t_new, is_tup, orig)

                    return _hook

                self._handles.append(attn_mod.register_forward_hook(_make_attn_capture(li)))
                self._handles.append(mlp_mod.register_forward_hook(_make_mlp_intervene(li)))

            elif mode == "uniform_mlp_damping":
                def _make_uniform_mlp(idx: int):
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                        t, is_tup, orig = _extract_primary_tensor(out)
                        sl = self._select_token_slice(t.shape[1])
                        if sl is None:
                            return out
                        m_sel = t[:, sl, :]
                        alpha = float(self.config.alpha)
                        t_new = t.clone()
                        t_new[:, sl, :] = (m_sel.float() * (1.0 - alpha)).to(m_sel.dtype)
                        m_rms = float(m_sel.float().norm(dim=-1).sum().item())
                        n_tok = int(m_sel.shape[0] * m_sel.shape[1])
                        self.stats.total_hooks_fired += 1
                        self.stats.active_tokens += n_tok
                        self.stats.triggered_tokens += n_tok
                        self.stats.sum_delta_rms += abs(alpha) * m_rms
                        self.stats.sum_mlp_rms += m_rms
                        return _repack_output(t_new, is_tup, orig)
                    return _hook

                self._handles.append(mlp_mod.register_forward_hook(_make_uniform_mlp(li)))

            elif mode == "attn_boost":
                def _make_attn_boost(idx: int):
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                        t, is_tup, orig = _extract_primary_tensor(out)
                        sl = self._select_token_slice(t.shape[1])
                        if sl is None:
                            return out
                        a_sel = t[:, sl, :]
                        beta = float(self.config.beta)
                        t_new = t.clone()
                        t_new[:, sl, :] = (a_sel.float() * (1.0 + beta)).to(a_sel.dtype)
                        a_rms = float(a_sel.float().norm(dim=-1).sum().item())
                        n_tok = int(a_sel.shape[0] * a_sel.shape[1])
                        self.stats.total_hooks_fired += 1
                        self.stats.active_tokens += n_tok
                        self.stats.triggered_tokens += n_tok
                        self.stats.sum_delta_rms += abs(beta) * a_rms
                        self.stats.sum_mlp_rms += a_rms
                        return _repack_output(t_new, is_tup, orig)
                    return _hook

                self._handles.append(attn_mod.register_forward_hook(_make_attn_boost(li)))

        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._last_attn.clear()


# ---------------------------------------------------------------------------
# Hard KV Masking Baseline (zero-hyperparameter naive deletion/masking)
# ---------------------------------------------------------------------------
def build_hard_kv_attention_mask(
    seq_len: int,
    masked_spans: Sequence[Tuple[int, int]],
    device: torch.device,
    *,
    keep_last_n: int = 1,
) -> torch.Tensor:
    """Create a [1, seq_len] 0/1 attention_mask zeroing out polluted spans."""
    mask = torch.ones((1, int(seq_len)), dtype=torch.long, device=device)
    safe_end = max(0, int(seq_len) - int(keep_last_n))
    for st, ed in masked_spans:
        s = max(0, min(int(st), safe_end))
        e = max(s, min(int(ed), safe_end))
        if e > s:
            mask[:, s:e] = 0
    return mask


@torch.no_grad()
def greedy_decode_with_hooks(
    model: nn.Module,
    tokenizer: Any,
    input_ids: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    controller: Optional[AttnMLPRebalanceController] = None,
    max_new_tokens: int = 192,
) -> Tuple[str, List[int]]:
    """Run prefill + greedy decode with optional AttnMLPRebalanceController & KV mask."""
    dev = input_ids.device
    eos_ids = set()
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if tok_eos is not None:
        if isinstance(tok_eos, (list, tuple)):
            eos_ids.update(int(x) for x in tok_eos)
        else:
            eos_ids.add(int(tok_eos))
    cfg_eos = getattr(getattr(model, "config", None), "eos_token_id", None)
    if cfg_eos is not None:
        if isinstance(cfg_eos, (list, tuple)):
            eos_ids.update(int(x) for x in cfg_eos)
        else:
            eos_ids.add(int(cfg_eos))

    gen_ids: List[int] = []

    def _run_loop() -> None:
        nonlocal attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=dev)
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        kv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())
        if nxt in eos_ids:
            return
        gen_ids.append(nxt)

        for _ in range(max_new_tokens - 1):
            cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            attention_mask = torch.cat(
                [attention_mask, torch.ones((1, 1), dtype=torch.long, device=dev)], dim=1
            )
            out = model(
                input_ids=cur,
                attention_mask=attention_mask,
                past_key_values=kv,
                use_cache=True,
            )
            kv = out.past_key_values
            nxt = int(out.logits[0, -1, :].argmax().item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)

    if controller is not None:
        with controller:
            _run_loop()
    else:
        _run_loop()

    text = tokenizer.decode(gen_ids, skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
    return text, gen_ids
