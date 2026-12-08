"""Unit tests for benchmark_prefix_cache_ttft.py."""

from __future__ import annotations

import unittest

from benchmark_prefix_cache_ttft import (
    aggregate_timing_records,
    compute_prefix_cache_hit_rate,
    format_markdown_table,
    length_bucket,
)


class TestTTFTBenchmark(unittest.TestCase):
    def test_prefix_cache_hit_rate_and_buckets(self) -> None:
        self.assertEqual(compute_prefix_cache_hit_rate(4000, 4500, 1000, "text_edit_reprefill"), 0.25)
        self.assertEqual(compute_prefix_cache_hit_rate(4000, 4500, 1000, "dual_gate_soft_v_decode_only"), 1.0)
        self.assertEqual(length_bucket(3000), "<4k")
        self.assertEqual(length_bucket(6000), "4k-8k")
        self.assertEqual(length_bucket(12000), "8k-16k")

    def test_aggregate_and_markdown_table(self) -> None:
        recs = [
            {
                "id": "s1",
                "poll_tokens": 6000,
                "text_edit_reprefill": {"ttft_ms": 200.0, "total_ms": 600.0, "gate_ms": 0.0, "prefix_hit_rate": 0.3},
                "dual_gate_kv_mask_decode_only": {"ttft_ms": 40.0, "total_ms": 440.0, "gate_ms": 18.0, "prefix_hit_rate": 1.0},
                "dual_gate_soft_v_decode_only": {"ttft_ms": 42.0, "total_ms": 442.0, "gate_ms": 18.0, "prefix_hit_rate": 1.0},
            },
            {
                "id": "s2",
                "poll_tokens": 10000,
                "text_edit_reprefill": {"ttft_ms": 400.0, "total_ms": 900.0, "gate_ms": 0.0, "prefix_hit_rate": 0.2},
                "dual_gate_kv_mask_decode_only": {"ttft_ms": 50.0, "total_ms": 550.0, "gate_ms": 20.0, "prefix_hit_rate": 1.0},
                "dual_gate_soft_v_decode_only": {"ttft_ms": 52.0, "total_ms": 552.0, "gate_ms": 20.0, "prefix_hit_rate": 1.0},
            },
        ]
        summary = aggregate_timing_records(recs)
        self.assertAlmostEqual(summary["overall"]["arms"]["dual_gate_kv_mask_decode_only"]["ttft_speedup_vs_reprefill"], 6.67, places=2)
        md = format_markdown_table(summary)
        self.assertIn("overall", md)
        self.assertIn("4k-8k", md)
        self.assertIn("8k-16k", md)


if __name__ == "__main__":
    unittest.main()
