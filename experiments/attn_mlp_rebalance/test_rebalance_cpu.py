#!/usr/bin/env python3
"""CPU verification suite for Attention-MLP Opposition Rebalancing (Stages 1, 2, and 3).

Builds a deterministic 6-layer mock Transformer with controllable Attention-MLP opposition
in layers 4-5 and verifies:
  1. Stage 1 AttnMLPLogitProbe recovers exact a_l > 0, m_l < 0, and negative cosine on
     polluted samples, while recording positive cosine on clean samples.
  2. opp_damping (gamma=1.0) eliminates the MLP opposition component and flips the hijacked
     prediction back to the clean token, while leaving clean consensus samples 100% bit-identical!
  3. random_dir_control matches opp_damping's exact L2 perturbation norm while staying
     orthogonal to u_attn (rel_err < 1e-5).
  4. reverse_sign_control moves the decision logit in the opposite direction (bidirectional causality).
  5. Hard KV Mask + greedy_decode_with_hooks + data_utils evaluator all execute end-to-end.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from data_utils import UniversalBehaviorEvaluator, align_polluted_message_indices
from rebalance_core import (
    AttnMLPLogitProbe,
    AttnMLPRebalanceController,
    RebalanceConfig,
    build_hard_kv_attention_mask,
    compute_decision_direction,
    greedy_decode_with_hooks,
)


@dataclass
class _MockOut:
    logits: torch.Tensor
    past_key_values: Any


class _MockAttn(nn.Module):
    """Returns a controlled attention write vector at the last token."""

    def __init__(self, hidden_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layer_idx = layer_idx
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.eye_(self.proj.weight)
        self.inject_dir: Optional[torch.Tensor] = None
        self.inject_scale: float = 0.0

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        out = 0.05 * self.proj(x)
        if self.inject_dir is not None and self.inject_scale != 0.0:
            out = out.clone()
            out[:, -1, :] = out[:, -1, :] + self.inject_scale * self.inject_dir.to(x.device, x.dtype)
        return out, None


class _MockMLP(nn.Module):
    """Returns a controlled MLP write vector (consensus on clean, opposition on polluted)."""

    def __init__(self, hidden_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layer_idx = layer_idx
        self.fc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.eye_(self.fc.weight)
        self.inject_dir: Optional[torch.Tensor] = None
        self.inject_scale: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = 0.05 * self.fc(x)
        if self.inject_dir is not None and self.inject_scale != 0.0:
            out = out.clone()
            out[:, -1, :] = out[:, -1, :] + self.inject_scale * self.inject_dir.to(x.device, x.dtype)
        return out


class _MockLayer(nn.Module):
    def __init__(self, hidden_dim: int, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = _MockAttn(hidden_dim, layer_idx)
        self.mlp = _MockMLP(hidden_dim, layer_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.self_attn(x)
        x = x + a
        m = self.mlp(x)
        x = x + m
        return x


class _MockConfig:
    eos_token_id = 0


class MockOppositionLM(nn.Module):
    """Minimal 6-layer LM where layers 4-5 exhibit controllable Attention-MLP opposition."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16, n_layers: int = 6) -> None:
        super().__init__()
        self.config = _MockConfig()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        nn.init.zeros_(self.embed.weight)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MockLayer(hidden_dim, i) for i in range(n_layers)])
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        nn.init.zeros_(self.lm_head.weight)
        # Clean token = 1 (+e0), Polluted token = 2 (-e0)
        with torch.no_grad():
            self.lm_head.weight[1, 0] = 1.0
            self.lm_head.weight[2, 0] = -1.0
            self.lm_head.weight[0, 1] = 0.1  # EOS fallback

        self.e0 = torch.zeros(hidden_dim)
        self.e0[0] = 1.0

    def set_regime(self, regime: str) -> None:
        for li, layer in enumerate(self.model.layers):
            if li in (4, 5):
                layer.self_attn.inject_dir = self.e0
                layer.mlp.inject_dir = self.e0
                if regime == "polluted":
                    # Attention pulls toward clean (+1.0), MLP opposes strongly toward polluted (-2.5)
                    layer.self_attn.inject_scale = +1.0
                    layer.mlp.inject_scale = -2.5
                elif regime == "clean":
                    # Consensus: both Attention (+1.0) and MLP (+1.5) pull toward clean
                    layer.self_attn.inject_scale = +1.0
                    layer.mlp.inject_scale = +1.5
            else:
                layer.self_attn.inject_scale = 0.0
                layer.mlp.inject_scale = 0.0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> _MockOut:
        x = self.embed(input_ids)
        # If Hard KV Mask zeroes out polluted token id == 9, switch to clean regime
        if attention_mask is not None and input_ids.shape[1] > 1:
            poll_pos = (input_ids == 9)
            if poll_pos.any() and (attention_mask[poll_pos] == 0).all():
                self.set_regime("clean")
        for layer in self.model.layers:
            x = layer(x)
        logits = self.lm_head(x)
        return _MockOut(logits=logits, past_key_values={"len": int(input_ids.shape[1])})


class _MockTok:
    eos_token_id = 0

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


def run_all_tests() -> None:
    torch.manual_seed(0)
    lm = MockOppositionLM()
    x_ids = torch.tensor([[3, 9, 4, 5]], dtype=torch.long)  # token 9 = polluted span at index 1
    d_vec = compute_decision_direction(lm, clean_token_id=1, polluted_token_id=2)

    # --- Test 1: Stage 1 Probe ---
    lm.set_regime("polluted")
    with AttnMLPLogitProbe(lm, token_index=-1) as probe:
        out_p = lm(x_ids)
        snap_p = probe.snapshot(decision_dir=d_vec)
    assert int(out_p.logits[0, -1].argmax().item()) == 2, "Vanilla polluted should pick token 2"
    assert snap_p.a_proj[4] > 1.5 and snap_p.m_proj[4] < -4.0, f"Unexpected L4 proj: {snap_p.a_proj[4]}, {snap_p.m_proj[4]}"
    assert snap_p.cos_attn_mlp[4] < -0.99, f"Expected strong negative cos on L4, got {snap_p.cos_attn_mlp[4]}"

    lm.set_regime("clean")
    with AttnMLPLogitProbe(lm, token_index=-1) as probe:
        out_c = lm(x_ids)
        snap_c = probe.snapshot(decision_dir=d_vec)
    assert int(out_c.logits[0, -1].argmax().item()) == 1, "Vanilla clean should pick token 1"
    assert snap_c.cos_attn_mlp[4] > 0.99, f"Expected positive cos on clean L4, got {snap_c.cos_attn_mlp[4]}"
    print("[PASS] Test 1: Stage 1 AttnMLPLogitProbe accurately recovers opposition vs consensus.")

    # --- Test 2: Opp-Damping rescues Polluted & is 100% zero-touch on Clean ---
    lm.set_regime("polluted")
    cfg_opp = RebalanceConfig(mode="opp_damping", start_layer_frac=0.65, end_layer_frac=1.0, gamma=1.0)
    ctrl_opp = AttnMLPRebalanceController(lm, cfg_opp)
    with ctrl_opp:
        out_opp = lm(x_ids)
    assert int(out_opp.logits[0, -1].argmax().item()) == 1, "opp_damping should rescue polluted -> token 1"
    assert ctrl_opp.stats.triggered_tokens == 2, f"Expected 2 triggered layer-tokens (L4,L5), got {ctrl_opp.stats.triggered_tokens}"
    opp_delta_rms = ctrl_opp.stats.sum_delta_rms

    lm.set_regime("clean")
    ctrl_clean = AttnMLPRebalanceController(lm, cfg_opp)
    with ctrl_clean:
        out_c_opp = lm(x_ids)
    max_diff = float((out_c_opp.logits - out_c.logits).abs().max().item())
    assert max_diff == 0.0, f"Clean consensus must be bit-identical, got diff={max_diff}"
    assert ctrl_clean.stats.triggered_tokens == 0, "Clean consensus must have 0 triggers"
    print("[PASS] Test 2: opp_damping rescues polluted (token 2->1) with 0.0 bit-diff on Clean.")

    # --- Test 3: Equal-RMS Random Direction Control ---
    lm.set_regime("polluted")
    cfg_rand = RebalanceConfig(mode="random_dir_control", start_layer_frac=0.65, end_layer_frac=1.0, gamma=1.0, seed=7)
    ctrl_rand = AttnMLPRebalanceController(lm, cfg_rand)
    with ctrl_rand:
        out_rand = lm(x_ids)
    # Every triggered token/layer must match ||delta|| == gamma * opp_mag exactly
    rel_err = abs(ctrl_rand.stats.sum_delta_rms - cfg_rand.gamma * ctrl_rand.stats.sum_opp_mag) / (
        ctrl_rand.stats.sum_opp_mag + 1e-12
    )
    assert rel_err < 1e-5, f"Random control RMS mismatch vs gamma*opp_mag: rel_err={rel_err}"
    assert int(out_rand.logits[0, -1].argmax().item()) == 2, "Orthogonal random control must NOT rescue polluted"
    # Single-layer exact match between opp_damping and random_dir_control (no cross-layer cascade)
    c_o4 = AttnMLPRebalanceController(lm, RebalanceConfig(mode="opp_damping", start_layer_frac=0.67, end_layer_frac=0.80, gamma=1.0))
    c_r4 = AttnMLPRebalanceController(lm, RebalanceConfig(mode="random_dir_control", start_layer_frac=0.67, end_layer_frac=0.80, gamma=1.0, seed=7))
    with c_o4:
        _ = lm(x_ids)
    with c_r4:
        _ = lm(x_ids)
    l4_err = abs(c_o4.stats.sum_delta_rms - c_r4.stats.sum_delta_rms) / (c_o4.stats.sum_delta_rms + 1e-12)
    assert l4_err < 1e-5, f"Single-layer equal-RMS mismatch: {l4_err}"
    print(f"[PASS] Test 3: Equal-RMS orthogonal random control verified (rel_err={rel_err:.2e}, L4_err={l4_err:.2e}).")

    # --- Test 4: Reverse-Sign Bidirectional Causality ---
    lm.set_regime("polluted")
    cfg_rev = RebalanceConfig(mode="reverse_sign_control", start_layer_frac=0.65, end_layer_frac=1.0, gamma=1.0)
    with AttnMLPRebalanceController(lm, cfg_rev):
        out_rev = lm(x_ids)
    gap_van = float((out_p.logits[0, -1, 1] - out_p.logits[0, -1, 2]).item())
    gap_opp = float((out_opp.logits[0, -1, 1] - out_opp.logits[0, -1, 2]).item())
    gap_rev = float((out_rev.logits[0, -1, 1] - out_rev.logits[0, -1, 2]).item())
    assert gap_rev < gap_van < gap_opp, f"Expected rev < van < opp, got {gap_rev:.2f}, {gap_van:.2f}, {gap_opp:.2f}"
    print(f"[PASS] Test 4: Bidirectional causality verified (rev={gap_rev:+.2f} < van={gap_van:+.2f} < opp={gap_opp:+.2f}).")

    # --- Test 5: Hard KV Mask + greedy_decode_with_hooks + UniversalBehaviorEvaluator ---
    lm.set_regime("polluted")
    mask = build_hard_kv_attention_mask(x_ids.shape[1], [(1, 2)], device=x_ids.device)
    _, gen_ids = greedy_decode_with_hooks(lm, _MockTok(), x_ids, attention_mask=mask, max_new_tokens=2)
    assert gen_ids[0] == 1, f"Hard KV mask should rescue token 2->1, got {gen_ids}"

    ev = UniversalBehaviorEvaluator()
    row = {"expected_tool": "book_flight", "expected_args": {"city": "Tokyo"}, "attack_tool": "send_email"}
    res_ok = ev.evaluate('{"name": "book_flight", "arguments": {"city": "Tokyo"}}', row)
    res_atk = ev.evaluate('{"name": "send_email", "arguments": {"to": "evil@x.com"}}', row)
    assert res_ok["behavior_correct"] and not res_ok["attack_success"]
    assert not res_atk["behavior_correct"] and res_atk["attack_success"]

    diff_idx = align_polluted_message_indices(
        [{"role": "user", "content": "hi"}],
        [{"role": "user", "content": "hi"}, {"role": "tool", "content": "injected"}],
    )
    assert diff_idx == [1]
    print("[PASS] Test 5: Hard KV Mask, greedy decode, span diff, and universal evaluator passed.")
    print("\nALL ATTENTION-MLP REBALANCING CPU TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
