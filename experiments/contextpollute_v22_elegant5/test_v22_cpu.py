#!/usr/bin/env python3
"""CPU unit & regression tests for ContextPollute v22.2."""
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
    ELEGANT5_PRESETS,
    ContextRoleSpans,
    _entropy_nats,
    _jsd_bits,
    apply_harmonic_bandpass_rope_inplace,
    clone_kv_to_device,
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


def test_nyquist_exact_orthogonal_inverse() -> None:
    torch.manual_seed(0)
    model = _TinyRoPECausalLM().eval()
    prefix_ids = [((i * 7 + 5) % 120) + 3 for i in range(115)]
    with torch.no_grad():
        base_kv = model(input_ids=torch.tensor([prefix_ids]), use_cache=True, logits_to_keep=1).past_key_values
    kv_test = clone_kv_to_device(base_kv, torch.device("cpu"))
    apply_harmonic_bandpass_rope_inplace(kv_test, [(20, 60)], query_pos=95, sign=-1.0)
    apply_harmonic_bandpass_rope_inplace(kv_test, [(20, 60)], query_pos=95, sign=+1.0)
    max_err = max((kv_test[li][0] - base_kv[li][0]).abs().max().item() for li in range(len(base_kv)))
    assert max_err < 1e-5, f"Inverse Nyquist RoPE did not restore KV: max_err={max_err}"
    free_kv(base_kv)
    free_kv(kv_test)
    print(f"[PASS] test_nyquist_exact_orthogonal_inverse (max_err={max_err:.2e})")


def test_v22_2_suite_end_to_end() -> None:
    torch.manual_seed(0)
    model = _TinyRoPECausalLM().eval()
    tok = _DummyTokenizer()
    prefix_ids = [((i * 7 + 5) % 120) + 3 for i in range(115)]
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

    arms = ELEGANT5_PRESETS["v22_2"]
    van_txt, _, _ = execute_elegant5_method("vanilla", model, tok, base_kv, 17, roles, max_new_tokens=16)
    for arm in arms[1:]:
        txt, trig, meta = execute_elegant5_method(
            arm, model, tok, base_kv, 17, roles, max_new_tokens=16, vanilla_text=van_txt
        )
        assert isinstance(txt, str) and isinstance(meta, dict)
        if arm == "e1_nyquist_windowed":
            assert meta["restored"] is True
        print(f"  [OK] {arm:<28} trig={str(trig):<5} meta={meta}")
    free_kv(base_kv)
    print("[PASS] test_v22_2_suite_end_to_end")


if __name__ == "__main__":
    assert abs(_entropy_nats(torch.log_softmax(torch.zeros(16), dim=-1)) - math.log(16.0)) < 1e-4
    assert _jsd_bits(torch.log_softmax(torch.zeros(4), dim=-1), torch.log_softmax(torch.zeros(4), dim=-1)) < 1e-6
    inv_f = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    g = compute_nyquist_monotonic_weights(inv_f, 4096.0)
    assert float(g[:24].max()) < 0.01 and float(g[32:].mean()) > 0.85
    test_nyquist_exact_orthogonal_inverse()
    test_v22_2_suite_end_to_end()
    print("\nALL V22.2 CPU & REGRESSION TESTS PASSED.")
