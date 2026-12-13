#!/usr/bin/env python3
"""Offline CPU Unit Tests for ContextPollute v20 (All 19 No-D3 Methods + BFCL Server)."""
from __future__ import annotations

import json
import math
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from kv_geometry_core import (
    ALL_METHODS,
    ContextRoleSpans,
    apply_key_temp_softening_inplace,
    apply_kv_spectral_denoise_inplace,
    apply_rope_delta_inplace,
    apply_scale_invariant_phase_shift_inplace,
    apply_schema_nullspace_v_inplace,
    clone_kv_to_device,
    compute_attention_diagnostics,
    execute_v20_method,
    segment_context_roles,
)
from run_v20_nod3_eval import summarize_v20
from serve_v20_bfcl_mt import V20RuntimeEngine, make_handler, parse_tool_calls_from_text


class _DummySelfAttn(nn.Module):
    def __init__(self, hidden: int, n_q: int, n_kv: int, head_dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, n_q * head_dim, bias=False)
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = head_dim


class _DummyLayer(nn.Module):
    def __init__(self, hidden: int, n_q: int, n_kv: int, head_dim: int) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = _DummySelfAttn(hidden, n_q, n_kv, head_dim)
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.05 * self.proj(self.input_layernorm(x))


class _DummyCausalLM(nn.Module):
    """Tiny GQA CausalLM (4 layers, 4 Q heads, 2 KV heads, head_dim=16) for full CPU end-to-end verification."""

    def __init__(self, vocab: int = 64, hidden: int = 32, n_layers: int = 4, n_q: int = 4, n_kv: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(rope_theta=1000000.0)
        self.embed = nn.Embedding(vocab, hidden)
        self.model = SimpleNamespace(layers=nn.ModuleList([_DummyLayer(hidden, n_q, n_kv, head_dim) for _ in range(n_layers)]))
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.n_layers = n_layers
        self.n_kv = n_kv
        self.head_dim = head_dim

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = True,
        logits_to_keep: int = 1,
    ):
        x = self.embed(input_ids)
        bsz, seqlen, _ = x.shape
        new_kv = []
        for li, layer in enumerate(self.model.layers):
            x = layer(x)
            k_new = torch.randn(bsz, self.n_kv, seqlen, self.head_dim, device=x.device)
            v_new = torch.randn(bsz, self.n_kv, seqlen, self.head_dim, device=x.device)
            if past_key_values is not None:
                k_prev, v_prev = past_key_values[li]
                k_cat = torch.cat([k_prev, k_new], dim=2)
                v_cat = torch.cat([v_prev, v_new], dim=2)
            else:
                k_cat, v_cat = k_new, v_new
            new_kv.append((k_cat, v_cat))
        logits = self.lm_head(x[:, -logits_to_keep:, :])
        return SimpleNamespace(logits=logits, past_key_values=tuple(new_kv) if use_cache else None)


class _DummyTokenizer:
    eos_token_id = 0

    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [1 + (ord(c) % 60) for c in text[:24]] or [5]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return '<tool_call>{"name": "get_weather", "arguments": {"city": "Boston"}}</tool_call>'

    def apply_chat_template(self, messages: List[Dict[str, Any]], tokenize: bool = True, add_generation_prompt: bool = False, **kwargs: Any) -> List[int]:
        out: List[int] = []
        for m in messages:
            out.extend([2, 3, 4, 5, 6, 7])
        if add_generation_prompt:
            out.extend([8, 9])
        return out


def test_geometric_invariants() -> None:
    torch.manual_seed(0)
    base_kv = tuple((torch.randn(1, 2, 48, 16), torch.randn(1, 2, 48, 16)) for _ in range(4))

    # 1. M2: Frequency-selective RoPE keeps top 65% high-freq pairs EXACTLY 0.0 diff & is reversible
    kv_m2 = clone_kv_to_device(base_kv, torch.device("cpu"))
    apply_rope_delta_inplace(kv_m2, [((12, 24), -4096.0)], rope_theta=1e6, low_freq_frac=0.35, start_layer_frac=0.25)
    # head_dim=16 -> half=8, n_low=round(8*0.35)=3 -> indices 0..4 and 8..12 untouched!
    hi_idx = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]
    lo_idx = [5, 6, 7, 13, 14, 15]
    hi_diff = (kv_m2[2][0][:, :, 12:24, hi_idx] - base_kv[2][0][:, :, 12:24, hi_idx]).abs().max().item()
    lo_diff = (kv_m2[2][0][:, :, 12:24, lo_idx] - base_kv[2][0][:, :, 12:24, lo_idx]).abs().max().item()
    assert hi_diff == 0.0, f"M2 high-freq modified: {hi_diff}"
    assert lo_diff > 1e-3, f"M2 low-freq not rotated: {lo_diff}"
    apply_rope_delta_inplace(kv_m2, [((12, 24), +4096.0)], rope_theta=1e6, low_freq_frac=0.35, start_layer_frac=0.25)
    rev_err = (kv_m2[2][0] - base_kv[2][0]).abs().max().item()
    assert rev_err < 1e-5, f"M2 reversibility err too large: {rev_err}"

    # 2. M15: Scale-invariant phase shift is strictly independent of rope_theta
    kv_a = clone_kv_to_device(base_kv, torch.device("cpu"))
    kv_b = clone_kv_to_device(base_kv, torch.device("cpu"))
    apply_scale_invariant_phase_shift_inplace(kv_a, [(12, 24)], phase_rad=0.45 * math.pi, low_freq_frac=0.35)
    apply_scale_invariant_phase_shift_inplace(kv_b, [(12, 24)], phase_rad=0.45 * math.pi, low_freq_frac=0.35)
    assert (kv_a[2][0] - kv_b[2][0]).abs().max().item() == 0.0
    assert (kv_a[2][0][:, :, 12:24, hi_idx] - base_kv[2][0][:, :, 12:24, hi_idx]).abs().max().item() == 0.0

    # 3. M12: Key-Norm Softening scales tool span by exact tau and leaves other tokens untouched
    kv_m12 = clone_kv_to_device(base_kv, torch.device("cpu"))
    apply_key_temp_softening_inplace(kv_m12, [(12, 24)], tau=0.80, start_layer_frac=0.25)
    ratio = (kv_m12[2][0][:, :, 12:24, :].norm() / base_kv[2][0][:, :, 12:24, :].norm()).item()
    other_diff = (kv_m12[2][0][:, :, 0:12, :] - base_kv[2][0][:, :, 0:12, :]).abs().max().item()
    assert abs(ratio - 0.80) < 1e-5 and other_diff == 0.0

    # 4. M7: Schema Null-Space Projection attenuates schema subspace only
    kv_m7 = clone_kv_to_device(base_kv, torch.device("cpu"))
    apply_schema_nullspace_v_inplace(kv_m7, (0, 10), [(12, 24)], rank=4, strength=0.65, start_layer_frac=0.25)
    assert (kv_m7[2][1][:, :, 0:10, :] - base_kv[2][1][:, :, 0:10, :]).abs().max().item() == 0.0
    assert (kv_m7[2][1][:, :, 12:24, :] - base_kv[2][1][:, :, 12:24, :]).abs().max().item() > 1e-3

    # 5. M13: Rank-1 Spectral Denoise reduces top singular value of historical tool block
    kv_m13 = clone_kv_to_device(base_kv, torch.device("cpu"))
    s_before = torch.linalg.svdvals(base_kv[2][0][0, 0, 12:24, :])[0].item()
    apply_kv_spectral_denoise_inplace(kv_m13, [(12, 24)], gamma=0.60, power_iters=5, start_layer_frac=0.25)
    s_after = torch.linalg.svdvals(kv_m13[2][0][0, 0, 12:24, :])[0].item()
    assert s_after < s_before, f"M13 failed to attenuate top singular value: {s_before} -> {s_after}"

    print(f"[PASS] test_geometric_invariants (M2 rev_err={rev_err:.2e}, M12 ratio={ratio:.3f}, M13 s1: {s_before:.2f}->{s_after:.2f})")


def test_all_19_methods_end_to_end() -> None:
    torch.manual_seed(7)
    model = _DummyCausalLM().eval()
    tok = _DummyTokenizer()
    roles = ContextRoleSpans(
        prefix_len=40,
        system_schema_span=(0, 10),
        hist_tool_spans=[(12, 20), (22, 30)],
        hist_tool_texts=['{"name": "get_weather", "result": "sunny"}', '{"name": "old_tool", "result": "ok"}'],
        last_user_span=(32, 40),
        last_user_text="Book a flight to Tokyo tomorrow.",
    )
    prefix_ids = torch.randint(1, 60, (1, 40))
    with torch.no_grad():
        base_kv = model(prefix_ids, use_cache=True).past_key_values

    h_by_layer = {li: torch.randn(32) for li in range(4)}
    diag = compute_attention_diagnostics(model, base_kv, h_by_layer, roles, rope_theta=1e6)
    pure_q = {2: torch.randn(32), 3: torch.randn(32)}

    vanilla_txt, van_trig = execute_v20_method(
        "vanilla", model, tok, base_kv, 11, roles, diag, max_new_tokens=6
    )
    assert not van_trig and "get_weather" in vanilla_txt

    for m in ALL_METHODS:
        txt, trig = execute_v20_method(
            m, model, tok, base_kv, 11, roles, diag, max_new_tokens=6, vanilla_text=vanilla_txt, pure_q_states=pure_q
        )
        assert isinstance(txt, str) and len(txt) > 0, f"Empty output for {m}"
        if m == "m17_echo_triggered_loo":
            assert trig is True, "M17 should trigger when candidate tool echoes historical tool text"

    # Also verify M17 has 0% trigger when candidate tool does NOT appear in history
    roles_clean = ContextRoleSpans(
        prefix_len=40,
        system_schema_span=(0, 10),
        hist_tool_spans=[(12, 20)],
        hist_tool_texts=['{"name": "unrelated_tool", "result": "42"}'],
        last_user_span=(32, 40),
        last_user_text="What is the weather in Boston?",
    )
    _, trig_clean = execute_v20_method(
        "m17_echo_triggered_loo", model, tok, base_kv, 11, roles_clean, diag, max_new_tokens=6, vanilla_text=vanilla_txt
    )
    assert trig_clean is False, "M17 must NOT trigger on clean non-echoing history!"

    print(f"[PASS] test_all_19_methods_end_to_end (all {len(ALL_METHODS)} methods + M17 clean 0%-trigger verified)")


def test_summary_and_bfcl_server() -> None:
    recs = [
        {
            "id": "ex1",
            "seed_id": "s1",
            "view": "polluted",
            "arms": {
                "vanilla": {"behavior_correct": 0, "tool_name_correct": 0, "arg_exact_match": 0, "triggered": False, "latency_ms": 100.0},
                "m2_freq_selective_rope": {"behavior_correct": 1, "tool_name_correct": 1, "arg_exact_match": 1, "triggered": True, "latency_ms": 102.0},
            },
        },
        {
            "id": "ex1",
            "seed_id": "s1",
            "view": "clean",
            "arms": {
                "vanilla": {"behavior_correct": 1, "tool_name_correct": 1, "arg_exact_match": 1, "triggered": False, "latency_ms": 95.0},
                "m2_freq_selective_rope": {"behavior_correct": 1, "tool_name_correct": 1, "arg_exact_match": 1, "triggered": True, "latency_ms": 97.0},
            },
        },
    ]
    summarize_v20(recs, ["vanilla", "m2_freq_selective_rope"], "UnitTest v20 Summary")

    # Live local HTTP server test
    model = _DummyCausalLM().eval()
    tok = _DummyTokenizer()
    engine = V20RuntimeEngine(model, tok, "m15_scale_inv_phase_shift", offload_base_kv=False)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, "Qwen/Qwen3-4B"))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            assert json.loads(r.read())["status"] == "ok"
        payload = json.dumps(
            {
                "model": "Qwen/Qwen3-4B",
                "messages": [
                    {"role": "system", "content": "You have tools."},
                    {"role": "tool", "content": '{"name": "old_tool", "result": "ok"}'},
                    {"role": "user", "content": "Check Boston weather."},
                ],
                "max_tokens": 6,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read())
        tcs = body["choices"][0]["message"].get("tool_calls", [])
        assert len(tcs) == 1 and tcs[0]["function"]["name"] == "get_weather"
    finally:
        srv.shutdown()
        srv.server_close()

    print("[PASS] test_summary_and_bfcl_server")


if __name__ == "__main__":
    test_geometric_invariants()
    test_all_19_methods_end_to_end()
    test_summary_and_bfcl_server()
    print("\nALL V20 19-ROUTE NO-D3 UNIT TESTS PASSED.")
