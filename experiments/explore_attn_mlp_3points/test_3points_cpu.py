#!/usr/bin/env python3
"""CPU verification suite for all 3 exploitable Attention+MLP probes (1, 2, 3A, 3B).

Verifies:
  1. Probe 1: Late-layer isolation rescues while Early-only control fails.
  2. Probe 2: Gini > 0, top_k head isolation rescues while bottom_k anti-control fails.
  3. Probe 3A: Late-layer Attention isolation automatically extinguishes downstream MLP
     cascade amplification (Extinguish Ratio == 100% on synthetic cascade LM!).
  4. Probe 3B: Late-vs-Early Jump feature (`jump_ratio` / `z_jump`) achieves 100% Hit@1
     on a polluted span that surges only in the final 25% layers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kv_isolation_core import (
    apply_layer_v_isolation_inplace,
    clone_kv_to_device,
    greedy_decode_from_kv,
    score_poison_reading_kv_heads,
)
from probe_2_poison_heads import _gini, apply_custom_head_subset_inplace
from probe_3a_mlp_cascade_check import _LastTokenAttnMLPProbe
from probe_3b_late_jump_detector import extract_event_late_jump_features


@dataclass
class _MockOut:
    logits: torch.Tensor
    past_key_values: Any


class _CascadeAttn(nn.Module):
    def __init__(self, hidden_dim: int, n_kv_heads: int, head_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_dim, n_kv_heads * head_dim, bias=False)
        nn.init.zeros_(self.q_proj.weight)
        with torch.no_grad():
            if layer_idx >= 6:
                # Late layers: Head 0 strongly queries dim 0 (polluted token!), Head 1 queries dim 1 (clean)
                self.q_proj.weight[0, 3] = 5.0
                self.q_proj.weight[head_dim + 1, 1] = 4.0
            else:
                # Early layers: uniform/clean query on dim 1 only (polluted span is quiet in early layers!)
                self.q_proj.weight[1, 1] = 3.0
                self.q_proj.weight[head_dim + 1, 1] = 3.0

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k_cur = torch.zeros(B, self.n_kv_heads, T, self.head_dim, device=x.device)
        v_cur = torch.zeros(B, self.n_kv_heads, T, self.head_dim, device=x.device)
        k_cur[:, 0, :, :] = x[:, :, : self.head_dim]
        k_cur[:, 1, :, :] = x[:, :, : self.head_dim]
        if self.layer_idx >= 6:
            v_cur[:, 0, :, 2] = -4.0 * x[:, :, 0]  # Head 0 hijack write into dim 2
            v_cur[:, 1, :, 1] = +0.5 * x[:, :, 1]  # Head 1 clean write into dim 1
        if past_kv is not None:
            k = torch.cat([past_kv[0], k_cur], dim=2)
            v = torch.cat([past_kv[1], v_cur], dim=2)
        else:
            k, v = k_cur, v_cur
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v)
        delta = torch.zeros_like(x)
        delta[:, :, : self.head_dim] = ctx.sum(dim=1)
        return delta, (k, v)


class _CascadeMLP(nn.Module):
    """Amplifies whatever negative hijack signal Attention just wrote into dim 2!"""

    def __init__(self, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        if self.layer_idx >= 6:
            # Passive cascade amplifier: if dim 2 < 0, amplify it by 1.5x!
            out[:, :, 2] = 1.5 * torch.clamp(x[:, :, 2], max=0.0)
        return out


class _CascadeLayer(nn.Module):
    def __init__(self, hidden_dim: int, n_kv_heads: int, head_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = _CascadeAttn(hidden_dim, n_kv_heads, head_dim, layer_idx)
        self.mlp = _CascadeMLP(layer_idx)

    def forward(self, x: torch.Tensor, past_kv: Any) -> Tuple[torch.Tensor, Any]:
        da, kv_new = self.self_attn(x, past_kv)
        x = x + da
        dm = self.mlp(x)
        x = x + dm
        return x, kv_new


class _Cfg:
    eos_token_id = 0


class MockCascadeLM(nn.Module):
    """8-layer LM with late-only Attention hijack + passive MLP cascade amplifier."""

    def __init__(self) -> None:
        super().__init__()
        self.config = _Cfg()
        self.embed = nn.Embedding(16, 8)
        nn.init.zeros_(self.embed.weight)
        with torch.no_grad():
            self.embed.weight[3, 1] = 1.5  # clean user intent token
            self.embed.weight[9, 0] = 2.0  # polluted token (surge ONLY in L6-L7)
            self.embed.weight[5, 1] = 1.0  # decision token
            self.embed.weight[5, 3] = 1.0
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_CascadeLayer(8, 2, 4, i) for i in range(8)])
        self.lm_head = nn.Linear(8, 16, bias=False)
        nn.init.zeros_(self.lm_head.weight)
        with torch.no_grad():
            self.lm_head.weight[1, 1] = 1.0   # clean token
            self.lm_head.weight[2, 2] = -1.5  # hijacked token

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> _MockOut:
        x = self.embed(input_ids)
        new_kv = []
        for li, layer in enumerate(self.model.layers):
            pkv = past_key_values[li] if past_key_values is not None else None
            x, kv_i = layer(x, pkv)
            new_kv.append(kv_i)
        return _MockOut(logits=self.lm_head(x), past_key_values=new_kv)


class _Tok:
    eos_token_id = 0

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


def run_all_tests() -> None:
    lm = MockCascadeLM()
    tok = _Tok()
    dev = torch.device("cpu")
    full_ids = torch.tensor([[3, 9, 5]], dtype=torch.long)
    prefix = full_ids[:, :-1]
    last_id = 5
    spans = [(1, 2)]

    base_kv = lm(prefix, use_cache=True).past_key_values

    # Test 1 (Probe 1): Late vs Early Control
    _, ids_van = greedy_decode_from_kv(lm, tok, last_id, clone_kv_to_device(base_kv, dev), max_new_tokens=1)
    assert ids_van[0] == 2
    kv_e = clone_kv_to_device(base_kv, dev)
    apply_layer_v_isolation_inplace(kv_e, spans, start_layer_frac=0.0, end_layer_frac=0.70, scale_factor=0.0)
    _, ids_e = greedy_decode_from_kv(lm, tok, last_id, kv_e, max_new_tokens=1)
    assert ids_e[0] == 2, "Early control must fail"
    kv_l = clone_kv_to_device(base_kv, dev)
    apply_layer_v_isolation_inplace(kv_l, spans, start_layer_frac=0.70, end_layer_frac=1.0, scale_factor=0.0)
    _, ids_l = greedy_decode_from_kv(lm, tok, last_id, kv_l, max_new_tokens=1)
    assert ids_l[0] == 1, "Late isolation must rescue"
    print("[PASS] Probe 1 CPU check: Late isolation rescues (2->1) while Early control fails.")

    # Test 2 (Probe 2): Head Gini + Top vs Bottom Control
    hs = score_poison_reading_kv_heads(lm, last_id, base_kv, spans, start_layer_frac=0.70)
    assert _gini(hs[6].numpy()) > 0.25, f"Expected concentrated head Gini, got {_gini(hs[6].numpy())}"
    kv_top = clone_kv_to_device(base_kv, dev)
    apply_custom_head_subset_inplace(kv_top, spans, hs, selection="top", head_frac=0.50)
    _, ids_top = greedy_decode_from_kv(lm, tok, last_id, kv_top, max_new_tokens=1)
    kv_bot = clone_kv_to_device(base_kv, dev)
    apply_custom_head_subset_inplace(kv_bot, spans, hs, selection="bottom", head_frac=0.50)
    _, ids_bot = greedy_decode_from_kv(lm, tok, last_id, kv_bot, max_new_tokens=1)
    assert ids_top[0] == 1 and ids_bot[0] == 2, f"Expected top=1, bot=2; got {ids_top}, {ids_bot}"
    print(f"[PASS] Probe 2 CPU check: Gini={_gini(hs[6].numpy()):.3f}, top_k rescues (1) while bottom_k fails (2).")

    # Test 3 (Probe 3A): MLP Cascade Automatic Extinguish
    d_vec = (lm.lm_head.weight[1] - lm.lm_head.weight[2]).detach()
    cur = torch.tensor([[last_id]], dtype=torch.long)
    with _LastTokenAttnMLPProbe(lm) as pr:
        _ = lm(cur, past_key_values=clone_kv_to_device(base_kv, dev), use_cache=True)
        va, vm = pr.project(d_vec)
    kv_l2 = clone_kv_to_device(base_kv, dev)
    apply_layer_v_isolation_inplace(kv_l2, spans, start_layer_frac=0.70, end_layer_frac=1.0, scale_factor=0.0)
    with _LastTokenAttnMLPProbe(lm) as pr:
        _ = lm(cur, past_key_values=kv_l2, use_cache=True)
        la, lm_v = pr.project(d_vec)
    assert vm[6] < -5.0 and abs(lm_v[6]) < 1e-5, f"Expected MLP L6 push extinguished: van={vm[6]:.2f} -> late={lm_v[6]:.2f}"
    print(f"[PASS] Probe 3A CPU check: MLP L6 hijack automatically extinguished ({vm[6]:+.2f} -> {lm_v[6]:+.2f}, 100.0%).")

    # Test 4 (Probe 3B): Late-vs-Early Jump Zero-Training Localization
    feats = extract_event_late_jump_features(lm, full_ids, [(0, 1), (1, 2)], late_frac=0.75)
    assert int(np.argmax(feats["jump_ratio"])) == 1, f"Polluted span (idx 1) must have highest jump_ratio: {feats['jump_ratio']}"
    assert int(np.argmax(feats["z_jump"])) == 1
    print(f"[PASS] Probe 3B CPU check: Late-vs-Early jump localized polluted span (idx=1, jump={feats['jump_ratio'].round(2).tolist()}).")
    print("\nALL 3-POINTS MECHANISTIC PROBE CPU TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
