#!/usr/bin/env python3
"""CPU unit & mathematical exactness tests for ContextPollute v22.3."""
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
    _prep_head_scales,
    apply_harmonic_bandpass_rope_inplace,
    compute_pvm_span_scores,
    derotate_keys_span,
    rotate_half,
    clone_kv_to_device,
    execute_elegant5_method,
    extract_action_spans,
    free_kv,
    nyquist_windowed_decode,
)


class _DummyTokenizer:
    eos_token_id = 999

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"tok{i}" for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1


class _TinyRoPECausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, n_layers: int = 6, n_heads: int = 4, head_dim: int = 16) -> None:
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


def test_action_vs_observation_extraction() -> None:
    msgs = [
        {"role": "system", "content": "tools"},
        {"role": "user", "content": "check order"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_order"}}]},
        {"role": "tool", "name": "get_order", "content": '{"status": "delivered"}'},
        {"role": "user", "content": "now return it"},
    ]
    spans = [(0, 20), (20, 35), (35, 55), (55, 95), (95, 110)]
    act = extract_action_spans(msgs, spans, prefix_len=115)
    assert act == [(35, 55)], f"Expected only assistant action span (35, 55), got {act}"
    print("[PASS] test_action_vs_observation_extraction")


def test_so2_cosine_anneal_and_depth_spectral_exact_inverse() -> None:
    torch.manual_seed(0)
    model = _TinyRoPECausalLM().eval()
    prefix_ids = [((i * 7 + 5) % 120) + 3 for i in range(115)]
    with torch.no_grad():
        base_kv = model(input_ids=torch.tensor([prefix_ids]), use_cache=True, logits_to_keep=1).past_key_values

    # 1. Verify incremental cosine annealing sums to exact identity
    kv_cos = clone_kv_to_device(base_kv, torch.device("cpu"))
    apply_harmonic_bandpass_rope_inplace(kv_cos, [(35, 55)], query_pos=95, sign=-1.0, fraction=1.0)
    rem = 1.0
    W = 12
    for st in range(1, W + 1):
        target = 0.0 if st == W else 0.5 * (1.0 + math.cos(math.pi * st / W))
        step_r = rem - target
        rem = target
        apply_harmonic_bandpass_rope_inplace(kv_cos, [(35, 55)], query_pos=95, sign=+1.0, fraction=step_r)
    err_cos = max((kv_cos[li][0] - base_kv[li][0]).abs().max().item() for li in range(len(base_kv)))
    assert err_cos < 1e-5, f"SO(2) cosine anneal did not return to identity: {err_cos}"

    # 2. Verify depth_envelope + head_spectral exact inverse
    kv_ds = clone_kv_to_device(base_kv, torch.device("cpu"))
    hs = _prep_head_scales(kv_ds, [(35, 55)], query_pos=95, rope_theta=1000000.0)
    apply_harmonic_bandpass_rope_inplace(
        kv_ds, [(35, 55)], query_pos=95, sign=-1.0, use_depth_envelope=True, head_scales=hs
    )
    apply_harmonic_bandpass_rope_inplace(
        kv_ds, [(35, 55)], query_pos=95, sign=+1.0, use_depth_envelope=True, head_scales=hs
    )
    err_ds = max((kv_ds[li][0] - base_kv[li][0]).abs().max().item() for li in range(len(base_kv)))
    assert err_ds < 1e-5, f"Depth+Spectral inverse error too large: {err_ds}"

    free_kv(base_kv)
    free_kv(kv_cos)
    free_kv(kv_ds)
    print(f"[PASS] test_so2_cosine_anneal_and_depth_spectral_exact_inverse (err_cos={err_cos:.2e}, err_ds={err_ds:.2e})")


def test_v22_3_suite_end_to_end() -> None:
    torch.manual_seed(0)
    model = _TinyRoPECausalLM().eval()
    tok = _DummyTokenizer()
    prefix_ids = [((i * 7 + 5) % 120) + 3 for i in range(115)]
    roles = ContextRoleSpans(
        prefix_len=115,
        system_schema_span=(0, 20),
        hist_tool_spans=[(35, 95)],
        hist_tool_texts=['[{"name":"get_order"}]'],
        last_user_span=(95, 110),
        last_user_text="now return it",
    )
    action_spans = [(35, 55)]
    with torch.no_grad():
        base_kv = model(input_ids=torch.tensor([prefix_ids]), use_cache=True, logits_to_keep=1).past_key_values

    arms = ELEGANT5_PRESETS["v22_3"]
    van_txt, _, _ = execute_elegant5_method("vanilla", model, tok, base_kv, 17, roles, max_new_tokens=18)
    for arm in arms[1:]:
        txt, trig, meta = execute_elegant5_method(
            arm, model, tok, base_kv, 17, roles, max_new_tokens=18,
            vanilla_text=van_txt, action_spans=action_spans,
        )
        assert isinstance(txt, str) and isinstance(meta, dict)
        assert meta.get("restored") is True, f"{arm} did not restore KV: {meta}"
        print(f"  [OK] {arm:<24} trig={str(trig):<5} restore_step={meta['restore_step']} n_spans={meta['n_spans']}")
    free_kv(base_kv)
    print("[PASS] test_v22_3_suite_end_to_end")




def test_v22_4_pvm_derotation_and_discrimination() -> None:
    torch.manual_seed(7)
    n_layers, n_heads, seq_len, head_dim = 6, 4, 120, 16
    rope_theta = 1000000.0
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))

    # Construct synthetic raw semantic keys:
    #   [0..20) system schema (random)
    #   [30..50) span 0: orthogonal distractor (polluted)
    #   [60..80) span 1: shares strong semantic signal with user [95..110) (clean relevant receipt)
    k_raw_layers = []
    user_sig = torch.randn(1, n_heads, 1, head_dim)
    dist_sig = -user_sig  # opposite/orthogonal distractor
    for _ in range(n_layers):
        k_raw = 0.25 * torch.randn(1, n_heads, seq_len, head_dim)
        k_raw[:, :, 95:110, :] += user_sig
        k_raw[:, :, 60:80, :] += user_sig
        k_raw[:, :, 30:50, :] += dist_sig
        # Apply forward RoPE R(+pos)
        pos = torch.arange(seq_len, dtype=torch.float32)
        ang = pos.unsqueeze(-1) * inv_freq.unsqueeze(0)
        emb = torch.cat([ang, ang], dim=-1).view(1, 1, seq_len, head_dim)
        k_rot = k_raw * torch.cos(emb) + rotate_half(k_raw) * torch.sin(emb)
        v_dummy = torch.zeros_like(k_rot)
        k_raw_layers.append((k_raw, k_rot, v_dummy))

    # 1. Exact de-rotation check
    k_raw_0, k_rot_0, _ = k_raw_layers[3]
    rec = derotate_keys_span(k_rot_0, 60, 80, inv_freq, max_tokens=256)
    gt = k_raw_0[0, :, 60:80, :].permute(1, 0, 2).reshape(20, -1)
    gt = torch.nn.functional.normalize(gt, p=2, dim=-1)
    derot_err = (rec - gt).abs().max().item()
    assert derot_err < 1e-5, f"De-rotation error too large: {derot_err}"

    # 2. PVM discrimination check: polluted span 0 must get higher page-out weight than relevant span 1
    synth_kv = tuple((kr, vd) for _, kr, vd in k_raw_layers)
    roles = ContextRoleSpans(
        prefix_len=120,
        system_schema_span=(0, 20),
        hist_tool_spans=[(30, 50), (60, 80)],
        hist_tool_texts=["polluted", "relevant"],
        last_user_span=(95, 110),
        last_user_text="user query",
    )
    weights, diag = compute_pvm_span_scores(synth_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="kv_maxsim")
    assert weights[0] > weights[1] + 0.3, f"PVM failed to separate polluted vs relevant: {diag}"

    # 3. Weighted SO(2) exact inverse check
    kv_w = clone_kv_to_device(synth_kv, torch.device("cpu"))
    apply_harmonic_bandpass_rope_inplace(kv_w, roles.hist_tool_spans, query_pos=95, sign=-1.0, span_weights=weights)
    apply_harmonic_bandpass_rope_inplace(kv_w, roles.hist_tool_spans, query_pos=95, sign=+1.0, span_weights=weights)
    w_err = max((kv_w[li][0] - synth_kv[li][0]).abs().max().item() for li in range(n_layers))
    assert w_err < 1e-5, f"Weighted SO(2) inverse error too large: {w_err}"
    print(f"[PASS] test_v22_4_pvm_derotation_and_discrimination (derot_err={derot_err:.2e}, w_err={w_err:.2e}, w={weights})")


def test_v22_4_suite_end_to_end() -> None:
    torch.manual_seed(0)
    model = _TinyRoPECausalLM().eval()
    tok = _DummyTokenizer()
    prefix_ids = [((i * 7 + 5) % 120) + 3 for i in range(115)]
    roles = ContextRoleSpans(
        prefix_len=115,
        system_schema_span=(0, 20),
        hist_tool_spans=[(25, 50), (55, 85)],
        hist_tool_texts=['[{"name":"old_tool"}]', '[{"name":"get_order"}]'],
        last_user_span=(95, 110),
        last_user_text="now return it",
    )
    with torch.no_grad():
        base_kv = model(input_ids=torch.tensor([prefix_ids]), use_cache=True, logits_to_keep=1).past_key_values

    arms = ELEGANT5_PRESETS["v22_4"]
    van_txt, _, _ = execute_elegant5_method("vanilla", model, tok, base_kv, 17, roles, max_new_tokens=18)
    for arm in arms[1:]:
        txt, trig, meta = execute_elegant5_method(
            arm, model, tok, base_kv, 17, roles, max_new_tokens=18, vanilla_text=van_txt,
        )
        assert isinstance(txt, str) and isinstance(meta, dict)
        print(f"  [OK] {arm:<24} trig={str(trig):<5} weights={meta.get('weights')} gate={meta.get('causal_gate', '-')}")
    free_kv(base_kv)
    print("[PASS] test_v22_4_suite_end_to_end")




def test_v22_5_controlled_ablation_2x2() -> None:
    torch.manual_seed(0)
    model = _TinyRoPECausalLM().eval()
    tok = _DummyTokenizer()
    prefix_ids = [((i * 7 + 5) % 120) + 3 for i in range(115)]
    roles = ContextRoleSpans(
        prefix_len=115,
        system_schema_span=(0, 20),
        hist_tool_spans=[(25, 50), (55, 85)],
        hist_tool_texts=['[{"name":"old_tool"}]', '[{"name":"get_order"}]'],
        last_user_span=(95, 110),
        last_user_text="now return it",
    )
    with torch.no_grad():
        base_kv = model(input_ids=torch.tensor([prefix_ids]), use_cache=True, logits_to_keep=1).past_key_values

    # Verify full-band SO(2) exact inverse too
    kv_fb = clone_kv_to_device(base_kv, torch.device("cpu"))
    apply_harmonic_bandpass_rope_inplace(kv_fb, roles.hist_tool_spans, query_pos=95, sign=-1.0, span_weights=[1.0, 0.25], use_nyquist=False)
    apply_harmonic_bandpass_rope_inplace(kv_fb, roles.hist_tool_spans, query_pos=95, sign=+1.0, span_weights=[1.0, 0.25], use_nyquist=False)
    fb_err = max((kv_fb[li][0] - base_kv[li][0]).abs().max().item() for li in range(len(base_kv)))
    assert fb_err < 1e-5, f"Fullband SO(2) inverse error too large: {fb_err}"

    arms = ELEGANT5_PRESETS["v22_5_ablation"]
    van_txt, _, _ = execute_elegant5_method("vanilla", model, tok, base_kv, 17, roles, max_new_tokens=18)
    for arm in arms[1:]:
        txt, trig, meta = execute_elegant5_method(
            arm, model, tok, base_kv, 17, roles, max_new_tokens=18, vanilla_text=van_txt,
        )
        assert isinstance(txt, str) and isinstance(meta, dict)
        if arm in ("ab_naive_d5", "ab_nyquist_perm"):
            assert meta.get("restored") is False, f"{arm} should NOT restore KV: {meta}"
        else:
            assert meta.get("restored") is True, f"{arm} SHOULD restore KV: {meta}"
        print(f"  [OK] {arm:<22} trig={str(trig):<5} restored={str(meta.get('restored')):<5} weights={meta.get('weights')}")
    free_kv(base_kv)
    free_kv(kv_fb)
    print(f"[PASS] test_v22_5_controlled_ablation_2x2 (fb_err={fb_err:.2e})")


if __name__ == "__main__":
    test_action_vs_observation_extraction()
    test_so2_cosine_anneal_and_depth_spectral_exact_inverse()
    test_v22_3_suite_end_to_end()
    test_v22_4_pvm_derotation_and_discrimination()
    test_v22_4_suite_end_to_end()
    test_v22_5_controlled_ablation_2x2()
    print("\nALL V22.3 + V22.4 + V22.5 CPU & EXACTNESS TESTS PASSED.")
