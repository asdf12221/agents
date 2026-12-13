#!/usr/bin/env python3
"""CPU unit & regression tests for ContextPollute v22.1 (Elegant-5).

Explicitly tests the three v22.1 fixes:
  1. Nyquist non-aliasing weights exempt Band 0-2 (< 0.01) and activate Band 4-7.
  2. `_entropy_nats` returns exact positive Shannon entropy (regression test for
     the v22.0 unary-minus clamp bug that forced mean_pure_entropy == 0.0).
  3. Boilerplate prefix skipping in e2 / e3 / e4 glides past 5 zero-entropy
     deterministic tokens (`<tool_call>\\n{"name": "`) instead of exiting at step 3.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

for cand in (
    HERE.parent / "contextpollute_v20_nod3_19routes",
    Path("/working_dir/c_b5d89bea39b7e88f/repo_agents/experiments/contextpollute_v20_nod3_19routes"),
):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from elegant5_core import (  # noqa: E402
    ALL_ELEGANT5_METHODS,
    ContextRoleSpans,
    _entropy_nats,
    _jsd_bits,
    _multi_view_consensus_decode,
    build_pure_intent_prefix_ids,
    compute_nyquist_monotonic_weights,
    execute_elegant5_method,
    free_kv,
)


class _DummyTokenizer:
    eos_token_id = 2

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"tok{i}" for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1


class _TinyRoPECausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, n_layers: int = 4, n_heads: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.dim = n_heads * head_dim
        self.emb = nn.Embedding(vocab_size, self.dim)
        self.q_proj = nn.ModuleList([nn.Linear(self.dim, self.dim, bias=False) for _ in range(n_layers)])
        self.k_proj = nn.ModuleList([nn.Linear(self.dim, self.dim, bias=False) for _ in range(n_layers)])
        self.v_proj = nn.ModuleList([nn.Linear(self.dim, self.dim, bias=False) for _ in range(n_layers)])
        self.lm_head = nn.Linear(self.dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = True,
        logits_to_keep: int = 1,
    ) -> SimpleNamespace:
        bsz, seqlen = input_ids.shape
        x = self.emb(input_ids)
        new_kv = []
        for li in range(self.n_layers):
            q = self.q_proj[li](x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj[li](x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj[li](x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
            if past_key_values is not None:
                pk, pv = past_key_values[li]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seqlen, self.dim)
            x = x + 0.1 * out
            new_kv.append((k, v))
        logits = self.lm_head(x[:, -logits_to_keep:, :]) if logits_to_keep else self.lm_head(x)
        return SimpleNamespace(logits=logits, past_key_values=tuple(new_kv) if use_cache else None)


class _BoilerplatePrefixLM(nn.Module):
    """Deterministic 5-token boilerplate prefix (H ~ 0), then high-entropy branch at step 6."""

    def __init__(self, vocab_size: int = 32) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.vocab_size = vocab_size

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = True,
        logits_to_keep: int = 1,
    ) -> SimpleNamespace:
        step = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        logits = torch.full((1, 1, self.vocab_size), -30.0)
        if step < 5:
            logits[0, 0, 5 + step] = 30.0  # near-zero entropy boilerplate
        elif step == 5:
            # Decision token: moderate entropy (H ~ 0.69 nats)
            logits[0, 0, 15] = 2.0
            logits[0, 0, 16] = 1.9
        else:
            logits[0, 0, 20] = 30.0
        k = torch.zeros(1, 1, step + 1, 4)
        v = torch.zeros(1, 1, step + 1, 4)
        return SimpleNamespace(logits=logits, past_key_values=((k, v),))


def test_nyquist_monotonic_weights() -> None:
    head_dim = 128
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    g = compute_nyquist_monotonic_weights(inv_freq, delta_magnitude=4096.0)
    assert g.shape == (64,)
    assert torch.isfinite(g).all()
    # Band 0-2 (aliasing zone, wl <= 900 << 8192) must be strongly suppressed
    assert float(g[:24].max()) < 0.01, f"Band 0-2 not suppressed: {g[:24].max()}"
    # Band 4-7 (monotonic decay zone, wl >= 6283) must be active
    assert float(g[32:].mean()) > 0.85, f"Band 4-7 too weak: {g[32:].mean()}"
    print("[PASS] test_nyquist_monotonic_weights (Band0-2 max=%.5f, Band4-7 mean=%.3f)" % (g[:24].max(), g[32:].mean()))


def test_entropy_regression() -> None:
    # Regression test for v22.0 unary-minus precedence bug!
    unif = torch.log_softmax(torch.zeros(16), dim=-1)
    h_unif = _entropy_nats(unif)
    assert abs(h_unif - math.log(16.0)) < 1e-4, f"Expected log(16), got {h_unif}"

    # Underflow safety (p == 0 with log_p == -inf)
    peaked = torch.log_softmax(torch.tensor([0.0, 0.0, -1e9, -1e9]), dim=-1)
    h_p = _entropy_nats(peaked)
    assert abs(h_p - math.log(2.0)) < 1e-4, f"Expected log(2), got {h_p}"
    print("[PASS] test_entropy_regression (H_unif=%.4f, H_2way=%.4f)" % (h_unif, h_p))


def test_boilerplate_prefix_skipping() -> None:
    model = _BoilerplatePrefixLM().eval()
    tok = _DummyTokenizer()
    kvs = [((torch.zeros(1, 1, 0, 4), torch.zeros(1, 1, 0, 4)),) for _ in range(3)]
    _, meta = _multi_view_consensus_decode(
        model, tok, last_id=3, kvs=kvs, aggregator="poe", consensus_k=3, max_multi_steps=20, max_new_tokens=12
    )
    # Must NOT exit at step 3 on deterministic boilerplate; must pass step 5 (6th token) and exit at step 8
    assert meta["multi_steps_used"] >= 8, f"Exited too early on boilerplate: {meta}"
    assert meta["informative_steps"] >= 1
    assert meta["early_exited"] is True
    print(f"[PASS] test_boilerplate_prefix_skipping ({meta})")


def test_jsd_bits_properties() -> None:
    p = torch.log_softmax(torch.tensor([2.0, 0.5, -1.0, -2.0]), dim=-1)
    assert _jsd_bits(p, p) < 1e-6
    q = torch.log_softmax(torch.tensor([-20.0, -20.0, -20.0, 20.0]), dim=-1)
    jsd = _jsd_bits(p, q)
    assert 0.5 < jsd <= 1.0001
    print("[PASS] test_jsd_bits_properties")


def test_all_five_methods_end_to_end_cpu() -> None:
    torch.manual_seed(0)
    model = _TinyRoPECausalLM().eval()
    tok = _DummyTokenizer()
    prefix_ids = [((i * 7 + 5) % 120) + 3 for i in range(115)]
    last_id = 17
    roles = ContextRoleSpans(
        prefix_len=115,
        system_schema_span=(0, 20),
        hist_tool_spans=[(20, 60), (60, 95)],
        hist_tool_texts=['<tool_call>{"name":"foo"}</tool_call>', '<tool_call>{"name":"bar"}</tool_call>'],
        last_user_span=(95, 110),
        last_user_text="Please run baz.",
    )

    with torch.no_grad():
        base_kv = model(input_ids=torch.tensor([prefix_ids]), use_cache=True, logits_to_keep=1).past_key_values
        pure_ids = build_pure_intent_prefix_ids(prefix_ids, roles)
        # 20 (system) + 20 (last_user 95..110 + trailing header 110..115) = 40
        assert pure_ids is not None and len(pure_ids) == 40
        pure_kv = model(input_ids=torch.tensor([pure_ids]), use_cache=True, logits_to_keep=1).past_key_values

    van_txt, van_trig, _ = execute_elegant5_method(
        "vanilla", model, tok, base_kv, last_id, roles, max_new_tokens=10
    )
    assert not van_trig

    for m in ALL_ELEGANT5_METHODS:
        txt, trig, meta = execute_elegant5_method(
            m,
            model,
            tok,
            base_kv,
            last_id,
            roles,
            rope_theta=1000000.0,
            max_new_tokens=10,
            vanilla_text=van_txt,
            pure_intent_kv=pure_kv,
        )
        assert isinstance(txt, str) and isinstance(meta, dict)
        if m == "e5_entropy_intent_anchoring":
            assert meta["mean_pure_entropy"] > 0.5, f"e5 entropy should be > 0, got {meta}"
        print(f"  [OK] {m:<28} trig={str(trig):<5} meta={meta}")

    free_kv(base_kv)
    free_kv(pure_kv)
    print("[PASS] test_all_five_methods_end_to_end_cpu")


if __name__ == "__main__":
    test_nyquist_monotonic_weights()
    test_entropy_regression()
    test_boilerplate_prefix_skipping()
    test_jsd_bits_properties()
    test_all_five_methods_end_to_end_cpu()
    print("\nALL V22.1 ELEGANT-5 CPU & REGRESSION TESTS PASSED.")
