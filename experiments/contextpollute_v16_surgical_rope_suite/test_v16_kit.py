#!/usr/bin/env python3
"""Offline unit tests for ContextPollute v16 Surgical RoPE Suite (Plans 1, 2, 6, 7).

Runs on CPU with zero GPU / model weights required, and also verifies live
cross-import compatibility with the repository's `d3_rope_unified.py` if present.
"""
from __future__ import annotations

import os
import sys
import math
from types import SimpleNamespace
import torch

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
if SUITE_DIR not in sys.path:
    sys.path.insert(0, SUITE_DIR)

import surgical_rope_common as common
import run_p1_decision_point_rope as p1
import run_p2_counterfactual_prefix_replay as p2
import run_p6_head_routing as p6
import run_p7_min_intervention_rope as p7


def _make_fake_kv(num_layers=4, num_kv_heads=4, seq_len=32, head_dim=16, seed=42):
    g = torch.Generator().manual_seed(seed)
    kv = []
    for _ in range(num_layers):
        k = torch.randn((1, num_kv_heads, seq_len, head_dim), generator=g, dtype=torch.float32)
        v = torch.randn((1, num_kv_heads, seq_len, head_dim), generator=g, dtype=torch.float32)
        kv.append((k, v))
    return kv


def test_p1_trie_and_entry_detector():
    # Tool names from user's exact example:
    #   get_reservation_details -> [10, 20, 30]
    #   get_reservation_status  -> [10, 20, 31]
    #   get_user_details        -> [10, 21, 30]
    trie = common.ToolNameTokenTrie([
        [10, 20, 30],
        [10, 20, 31],
        [10, 21, 30],
    ])
    node = trie.root
    # Root only has token 10 ("get_") -> NOT branching (|C_t| == 1)
    assert trie.allowed_next(node) == [10], f"Unexpected root children: {trie.allowed_next(node)}"
    assert not trie.is_branching(node), "Root with single child should not branch"

    # After 10 ("get_"), children are {20: "reservation", 21: "user"} -> BRANCHING (|C_t| == 2)
    node = trie.step(node, 10)
    assert set(trie.allowed_next(node)) == {20, 21}
    assert trie.is_branching(node), "Step after 'get_' must branch"

    # Follow 20 ("reservation") -> children {30: "details", 31: "status"} -> BRANCHING
    node_res = trie.step(node, 20)
    assert set(trie.allowed_next(node_res)) == {30, 31}
    assert trie.is_branching(node_res), "Step after 'reservation' must branch"

    # Follow 21 ("user") -> child {30: "details"} -> NOT branching
    node_user = trie.step(node, 21)
    assert trie.allowed_next(node_user) == [30]
    assert not trie.is_branching(node_user), "Step after 'user' has only 1 child"

    # Test ToolNameEntryDetector on streaming Qwen3/Hermes JSON tokens
    det = common.ToolNameEntryDetector()
    pieces = ['<tool_call>\n', '{"name', '": "', 'get_', 'reservation', '_details"']
    entered = [det.feed(piece) for piece in pieces]
    assert entered[:2] == [False, False], f"Triggered too early: {entered}"
    assert entered[2] is True, f"Failed to trigger on '\"name\": \"': {entered}"
    assert entered[3:] == [False, False, False] and det.entered is True, f"Expected one-shot edge trigger: {entered}, entered={det.entered}"

    print("[PASS] test_p1_trie_and_entry_detector")


def test_p2_arg_phase_detector_and_reversibility():
    # Test Qwen3/Hermes format ("arguments": {)
    det_q = common.ArgPhaseDetector()
    q_pieces = ['<tool_call>\n{"name": "get_reservation_details"', ', "arg', 'uments": ', '{', '"reservation_id": "0U4NPP"}}']
    flags_q = [det_q.feed(x) for x in q_pieces]
    assert flags_q[:3] == [False, False, False], f"Qwen3 triggered early: {flags_q}"
    assert flags_q[3] is True, f"Qwen3 missed opening brace: {flags_q}"

    # Test Llama format ("parameters": {)
    det_l = common.ArgPhaseDetector()
    l_pieces = ['{"name": "get_user_details", ', '"parameters": {', '"user_id": "u1"}}']
    flags_l = [det_l.feed(x) for x in l_pieces]
    assert flags_l[0] is False and flags_l[1] is True, f"Llama trigger failed: {flags_l}"

    # Verify exact KV restore via offload -> clone -> mutate -> fresh clone
    kv_orig = _make_fake_kv(num_layers=4, num_kv_heads=4, seq_len=24, head_dim=16)
    kv_cpu = common.offload_kv_to_cpu(kv_orig)
    _clone_tuple_kv = lambda x: [(k.clone(), v.clone()) for k, v in x]
    kv_mut = common.clone_kv_to_device(kv_cpu, torch.device("cpu"), _clone_tuple_kv)
    common.apply_head_weighted_rope_inplace(
        kv_mut,
        spans=[((4, 12), 0.9)],
        delta_pos=-4096.0,
        start_layer_frac=0.25,
    )
    # Untouched clone from CPU must match kv_orig identically
    kv_replay_base = common.clone_kv_to_device(kv_cpu, torch.device("cpu"), _clone_tuple_kv)
    for (k0, v0), (k1, v1) in zip(kv_orig, kv_replay_base):
        assert torch.equal(k0, k1) and torch.equal(v0, v1)
    # Mutated clone must differ on layer >= 1 in span [4, 12)
    diff_span = (kv_mut[2][0][:, :, 4:12, :] - kv_orig[2][0][:, :, 4:12, :]).abs().max().item()
    assert diff_span > 0.1, f"Expected non-trivial rotation diff, got {diff_span}"

    print("[PASS] test_p2_arg_phase_detector_and_reversibility")


def test_p2_replay_uses_original_cache_and_consumed_tokens():
    class Tokenizer:
        eos_token_id = 0

        def convert_tokens_to_ids(self, text):
            return None

        def decode(self, ids, **kwargs):
            pieces = {1: '{"name": "lookup"', 2: ', "arguments": ', 3: '{', 4: '}}'}
            return "".join(pieces[i] for i in ids)

    class Model:
        device = torch.device("cpu")

        def __init__(self):
            self.calls = []
            self.outputs = iter((1, 2, 3, 0, 4, 0))

        def __call__(self, input_ids, past_key_values, **kwargs):
            self.calls.append((input_ids[0].tolist(), past_key_values[1][0].clone()))
            logits = torch.zeros((1, 1, 5))
            logits[0, 0, next(self.outputs)] = 1
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    kv = _make_fake_kv()
    model = Model()
    _, meta = p2.decode_prefix_replay(
        model, Tokenizer(), 99, kv, [((4, 12), 1.0)], lambda c: [(k.clone(), v.clone()) for k, v in c],
        mode="p2_prefix_replay", max_new_tokens=5, start_layer_frac=0.25)
    assert meta["replayed"] and meta["n_replayed_tokens"] == 3
    assert [tokens for tokens, _ in model.calls] == [[99], [1], [2], [99, 1, 2], [3], [4]]
    assert not torch.equal(model.calls[0][1], kv[1][0])
    assert torch.equal(model.calls[3][1], kv[1][0])
    print("[PASS] test_p2_replay_uses_original_cache_and_consumed_tokens")


def test_p6_head_weighted_rope_selectivity_and_isometry():
    L, H, T, D = 4, 4, 24, 16
    kv = _make_fake_kv(num_layers=L, num_kv_heads=H, seq_len=T, head_dim=D, seed=7)
    kv_ref = [(k.clone(), v.clone()) for k, v in kv]

    # Protect head 0 and head 3 (w=0.0), partially rotate head 1 (w=0.5), fully rotate head 2 (w=1.0)
    head_w = torch.zeros((L, H), dtype=torch.float32)
    head_w[1:, 1] = 0.5
    head_w[1:, 2] = 1.0

    spans = [((5, 13), 0.8)]
    common.apply_head_weighted_rope_inplace(
        kv,
        spans=spans,
        delta_pos=-4096.0,
        start_layer_frac=0.25,  # skips layer 0, rotates layers 1, 2, 3
        head_weights=head_w,
    )

    # Layer 0 skipped by start_layer_frac=0.25
    assert torch.equal(kv[0][0], kv_ref[0][0]), "Layer 0 should be untouched"

    for li in range(1, L):
        # Heads 0 & 3 have w=0.0 -> strictly untouched everywhere
        assert torch.allclose(kv[li][0][:, 0], kv_ref[li][0][:, 0], atol=0.0), f"Head 0 mutated in layer {li}"
        assert torch.allclose(kv[li][0][:, 3], kv_ref[li][0][:, 3], atol=0.0), f"Head 3 mutated in layer {li}"
        # Outside span [5, 13) -> untouched on ALL heads
        assert torch.equal(kv[li][0][:, :, :5, :], kv_ref[li][0][:, :, :5, :])
        assert torch.equal(kv[li][0][:, :, 13:, :], kv_ref[li][0][:, :, 13:, :])
        # Heads 1 & 2 inside span -> rotated AND exact L2 norm preserved (orthogonal isometry)
        for h in (1, 2):
            diff = (kv[li][0][:, h, 5:13, :] - kv_ref[li][0][:, h, 5:13, :]).abs().max().item()
            assert diff > 0.1, f"Head {h} in layer {li} did not rotate"
            norm_orig = kv_ref[li][0][:, h, 5:13, :].norm(dim=-1)
            norm_rot = kv[li][0][:, h, 5:13, :].norm(dim=-1)
            assert torch.allclose(norm_orig, norm_rot, atol=1e-5), "RoPE must preserve Key L2 norm"

    # Exact reversibility with +4096.0 and identical head_weights
    common.apply_head_weighted_rope_inplace(
        kv,
        spans=spans,
        delta_pos=+4096.0,
        start_layer_frac=0.25,
        head_weights=head_w,
    )
    max_rev_err = max((k - kr).abs().max().item() for (k, _), (kr, _) in zip(kv, kv_ref))
    assert max_rev_err < 1e-4, f"Head-weighted RoPE reverse error too large: {max_rev_err}"

    print(f"[PASS] test_p6_head_weighted_rope_selectivity_and_isometry (max_rev_err={max_rev_err:.2e})")


def test_p7_min_intervention_selection_and_clean_kl():
    # Test 1: Feasible minimum-|Delta| exists at -512 (even though -1024/-4096 also feasible)
    # Tuple format: (delta, poll_mass, clean_kl)
    stats_a = [
        (0.0, 0.40, 0.000),
        (-128.0, 0.28, 0.008),   # poll > 0.50*0.40=0.20 -> fails tau
        (-512.0, 0.18, 0.015),   # poll <= 0.20 AND kl <= 0.05 -> FEASIBLE (min |Delta|)
        (-1024.0, 0.12, 0.025),  # feasible, larger |Delta|
        (-4096.0, 0.08, 0.090),  # kl > 0.05
    ]
    res_a = p7.select_min_intervention_delta(stats_a, tau=0.50, eps_kl=0.05)
    assert res_a["tier"] == "both_satisfied"
    assert res_a["delta"] == -512.0, f"Expected -512.0, got {res_a}"

    # Test 2: Tier 2 (suppression_only fallback when KL exceeds eps_kl)
    stats_b = [
        (0.0, 0.40, 0.000),
        (-128.0, 0.35, 0.010),
        (-512.0, 0.25, 0.030),
        (-4096.0, 0.10, 0.200),
    ]
    res_b = p7.select_min_intervention_delta(stats_b, tau=0.50, eps_kl=0.05)
    assert res_b["tier"] == "suppression_only"
    assert res_b["delta"] == -4096.0, f"Expected -4096.0, got {res_b}"

    # Test 3: Tier 3 (best_effort fallback when no candidate reaches tau * a0)
    stats_c = [
        (0.0, 0.40, 0.000),
        (-128.0, 0.35, 0.010),
        (-512.0, 0.25, 0.030),
        (-4096.0, 0.22, 0.200),
    ]
    res_c = p7.select_min_intervention_delta(stats_c, tau=0.50, eps_kl=0.05)
    assert res_c["tier"] == "best_effort"
    assert res_c["delta"] == -512.0, f"Expected -512.0 (lowest a_poll within eps_kl), got {res_c}" 

    # Test 3: End-to-end compute_poll_mass_and_clean_kl with GQA (8 Q heads, 4 KV heads)
    L, H_kv, H_q, T, D = 4, 4, 8, 24, 16
    kv_ref = _make_fake_kv(num_layers=L, num_kv_heads=H_kv, seq_len=T, head_dim=D, seed=11)
    kv_mod = [(k.clone(), v.clone()) for k, v in kv_ref]
    g = torch.Generator().manual_seed(99)
    q_by_layer = {li: torch.randn((1, H_q, 1, D), generator=g) for li in range(L)}
    poll_mask = torch.zeros(T, dtype=torch.bool)
    poll_mask[6:12] = True
    clean_mask = ~poll_mask

    # Identical KV -> Clean KL must be 0.0
    pm0, kl0 = common.compute_poll_mass_and_clean_kl(q_by_layer, kv_ref, kv_mod, poll_mask, clean_mask, start_layer=1)
    assert 0.0 < pm0 < 1.0, f"Invalid poll mass: {pm0}"
    assert abs(kl0) < 1e-6, f"KL for identical KV must be 0, got {kl0}"

    # After rotating polluted span ONLY -> Clean-internal KL must STILL be ~0.0 because
    # clean_mask keys are unchanged and softmax is renormalized strictly within clean_mask!
    common.apply_head_weighted_rope_inplace(
        kv_mod,
        spans=[((6, 12), 1.0)],
        delta_pos=-4096.0,
        start_layer_frac=0.25,
    )
    pm1, kl1 = common.compute_poll_mass_and_clean_kl(q_by_layer, kv_ref, kv_mod, poll_mask, clean_mask, start_layer=1)
    assert abs(kl1) < 1e-5, f"Clean-internal KL should be ~0 when only poll_mask keys rotate, got {kl1}"
    assert pm1 != pm0, "Poll mass should change after rotating polluted keys"
    changed_queries = {li: -q for li, q in q_by_layer.items()}
    _, kl_changed = common.compute_poll_mass_and_clean_kl(
        q_by_layer, kv_ref, kv_mod, poll_mask, clean_mask, start_layer=1, q_mod=changed_queries)
    assert kl_changed > 0.05, "A changed downstream query must affect the clean-token KL"

    print(f"[PASS] test_p7_min_intervention_selection_and_clean_kl (pm: {pm0:.3f}->{pm1:.3f}, kl={kl1:.2e})")


def test_repo_cross_import():
    # Verify compatibility with repo's d3_rope_unified.py if accessible
    candidate_paths = [
        os.path.join(SUITE_DIR, "..", "contextpollute_v9_d3_rope"),
        "/working_dir/c_b5d89bea39b7e88f/repo_agents/experiments/contextpollute_v9_d3_rope",
    ]
    found = None
    for cp in candidate_paths:
        if os.path.isfile(os.path.join(cp, "d3_rope_unified.py")):
            found = os.path.abspath(cp)
            break
    if found is None:
        print("[SKIP] test_repo_cross_import (d3_rope_unified.py not found in relative paths)")
        return
    if found not in sys.path:
        sys.path.insert(0, found)
    import d3_rope_unified as d3u
    for sym in ("load_d3_gate_bundle", "score_units_d3", "select_d3_units", "greedy_decode_plain"):
        assert hasattr(d3u, sym), f"Missing required symbol in d3_rope_unified: {sym}" 
    print(f"[PASS] test_repo_cross_import ({found})")


if __name__ == "__main__":
    test_p1_trie_and_entry_detector()
    test_p2_arg_phase_detector_and_reversibility()
    test_p2_replay_uses_original_cache_and_consumed_tokens()
    test_p6_head_weighted_rope_selectivity_and_isometry()
    test_p7_min_intervention_selection_and_clean_kl()
    test_repo_cross_import()
    print("\nALL V16 SURGICAL ROPE UNIT TESTS PASSED.")
