#!/usr/bin/env python3
"""Unit tests for benchmark_prefix_cache_ttft_v2.py (CPU-only, fast)."""

import torch
import benchmark_prefix_cache_ttft_v2 as bench


def test_prefix_cache_hit_rates():
    assert bench.compute_prefix_cache_hit_rate(4000, 4500, 1000, "text_edit_reprefill") == 0.25
    assert bench.compute_prefix_cache_hit_rate(4000, 4500, 1000, "dual_gate_soft_v_decode_only") == 1.0
    assert bench.compute_prefix_cache_hit_rate(4000, 4500, 1000, "dual_gate_kv_mask_decode_only") == 1.0


def test_gpu_fast_unit_summaries_and_scoring():
    torch.manual_seed(0)
    d = 16
    prefix_len = 30
    h_prefix = torch.randn(prefix_len, d)
    poll_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "call1"},
        {"role": "tool", "content": "resp1"},
        {"role": "assistant", "content": "call2"},
        {"role": "tool", "content": "resp2"},
    ]
    msg_spans = [(0, 5), (5, 10), (10, 14), (14, 20), (20, 24), (24, 30)]

    unit_spans, unit_means, unit_rel_pos, ctx_mean = bench.precompute_unit_summaries_gpu(
        poll_msgs, msg_spans, prefix_len, h_prefix, atomic_closure=True
    )
    assert unit_spans == [(10, 20), (20, 30)], f"Unexpected atomic spans: {unit_spans}"
    assert unit_means.shape == (2, d)
    assert unit_rel_pos.shape == (2, 1)
    assert ctx_mean.shape == (d,)

    dec_w = torch.ones(d)
    rcpt_w = torch.zeros(3 * d + 3)
    # Force high probability on all units
    p_call, selected = bench.score_units_gpu_fast(
        hq_dec=torch.ones(d),
        hq_rcpt=torch.ones(d),
        unit_spans=unit_spans,
        unit_means=unit_means,
        unit_rel_pos=unit_rel_pos,
        ctx_mean=ctx_mean,
        dec_w=dec_w,
        dec_b=2.0,
        rcpt_w=rcpt_w,
        rcpt_b=3.0,
        feature_mode="domain_invariant",
        call_threshold=0.5,
        receipt_threshold=0.55,
        margin_over_median=0.0,
        max_masked_units=2,
    )
    assert p_call > 0.9
    assert len(selected) == 2

    # When call_gate closes, selected must be empty
    p_call_low, selected_low = bench.score_units_gpu_fast(
        hq_dec=-torch.ones(d),
        hq_rcpt=torch.ones(d),
        unit_spans=unit_spans,
        unit_means=unit_means,
        unit_rel_pos=unit_rel_pos,
        ctx_mean=ctx_mean,
        dec_w=dec_w,
        dec_b=-5.0,
        rcpt_w=rcpt_w,
        rcpt_b=3.0,
        call_threshold=0.5,
    )
    assert p_call_low < 0.1 and selected_low == []


def test_aggregation_and_position_sweep_markdown():
    recs = [
        {
            "poll_tokens": 5000,
            "text_edit_reprefill": {"ttft_ms": 200.0, "total_ms": 1200.0, "gate_ms": 0.0, "prefix_hit_rate": 0.85},
            "dual_gate_kv_mask_decode_only": {"ttft_ms": 110.0, "total_ms": 1100.0, "gate_ms": 0.4, "prefix_hit_rate": 1.0},
            "dual_gate_soft_v_decode_only": {"ttft_ms": 60.0, "total_ms": 1020.0, "gate_ms": 0.4, "prefix_hit_rate": 1.0},
            "position_sweep": {
                "pos_25pct": {"reprefill_ttft_ms": 600.0},
                "pos_50pct": {"reprefill_ttft_ms": 400.0},
                "pos_75pct": {"reprefill_ttft_ms": 240.0},
            },
        }
    ]
    summary = bench.aggregate_timing_records(recs)
    pos = bench.aggregate_position_sweep(recs, [0.25, 0.50, 0.75])
    assert summary["overall"]["arms"]["dual_gate_soft_v_decode_only"]["ttft_speedup_vs_reprefill"] == 3.33
    assert pos["pos_25pct"]["soft_v_speedup"] == 10.0
    md = bench.format_markdown_table(summary, pos)
    assert "pos_25pct" in md and "10.00x" in md


if __name__ == "__main__":
    test_prefix_cache_hit_rates()
    test_gpu_fast_unit_summaries_and_scoring()
    test_aggregation_and_position_sweep_markdown()
    print("ALL 3 UNIT TESTS PASSED!")
