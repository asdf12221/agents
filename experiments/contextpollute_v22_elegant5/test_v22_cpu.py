#!/usr/bin/env python3
"""CPU unit & integration tests for ContextPollute v22 (Elegant-5).

Verifies all 5 zero-training schemes end-to-end on CPU using only PyTorch
(no GPU, downloaded weights, or `transformers` package required).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Ensure sibling v20 kv_geometry_core is importable
for cand in (
    HERE.parent / "contextpollute_v20_nod3_19routes",
    Path("/working_dir/c_b5d89bea39b7e88f/repo_agents/experiments/contextpollute_v20_nod3_19routes"),
):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from elegant5_core import (  # noqa: E402
    ALL_ELEGANT5_METHODS,
    ContextRoleSpans,
    _jsd_bits,
    build_pure_intent_prefix_ids,
    compute_harmonic_bandpass_weights,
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
    """Minimal pure-PyTorch CausalLM returning HuggingFace-compatible legacy KV tuples."""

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


def test_harmonic_bandpass_weights() -> None:
    head_dim = 128
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    g_short = compute_harmonic_bandpass_weights(inv_freq, characteristic_distance=256.0)
    g_long = compute_harmonic_bandpass_weights(inv_freq, characteristic_distance=4096.0)

    assert g_short.shape == (64,)
    assert torch.isfinite(g_short).all() and (g_short >= 0.0).all() and (g_short <= 1.0).all()
    assert int(g_long.argmax()) > int(g_short.argmax()), "Bandpass peak should track context distance!"
    assert float(g_short[0]) < 1e-3 and float(g_long[0]) < 1e-6
    print("[PASS] test_harmonic_bandpass_weights")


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
        system_schema_span=(0, 20),
        hist_tool_spans=[(20, 60), (60, 95)],
        hist_tool_texts=['<tool_call>{"name":"foo"}</tool_call>', '<tool_call>{"name":"bar"}</tool_call>'],
        last_user_span=(95, 115),
        last_user_text="Please run baz.",
        prefix_len=115,
    )

    with torch.no_grad():
        base_kv = model(input_ids=torch.tensor([prefix_ids]), use_cache=True, logits_to_keep=1).past_key_values
        pure_ids = build_pure_intent_prefix_ids(prefix_ids, roles)
        assert pure_ids is not None and len(pure_ids) == 40
        pure_kv = model(input_ids=torch.tensor([pure_ids]), use_cache=True, logits_to_keep=1).past_key_values

    van_txt, van_trig, _ = execute_elegant5_method(
        "vanilla", model, tok, base_kv, last_id, roles, max_new_tokens=10
    )
    assert not van_trig and isinstance(van_txt, str)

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
        assert isinstance(txt, str), f"{m} returned non-str"
        assert isinstance(meta, dict), f"{m} returned non-dict meta"
        print(f"  [OK] {m:<28} trig={str(trig):<5} meta={meta}")

    # Verify zero-history fallback returns exact vanilla with triggered=False
    clean_no_hist = ContextRoleSpans(
        system_schema_span=(0, 20),
        hist_tool_spans=[],
        hist_tool_texts=[],
        last_user_span=(95, 115),
        last_user_text="Please run baz.",
        prefix_len=115,
    )
    for m in ALL_ELEGANT5_METHODS:
        txt, trig, _ = execute_elegant5_method(
            m,
            model,
            tok,
            base_kv,
            last_id,
            clean_no_hist,
            max_new_tokens=10,
            vanilla_text=van_txt,
            pure_intent_kv=pure_kv,
        )
        assert not trig and txt == van_txt, f"{m} failed zero-history identity!"

    free_kv(base_kv)
    free_kv(pure_kv)
    print("[PASS] test_all_five_methods_end_to_end_cpu")


if __name__ == "__main__":
    test_harmonic_bandpass_weights()
    test_jsd_bits_properties()
    test_all_five_methods_end_to_end_cpu()
    print("\nALL V22 ELEGANT-5 CPU TESTS PASSED.")
