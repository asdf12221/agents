# SpatialCRDT v2 Rendered GT 40

Generated locally from the original `spatial_crdt_v2.zip` (SHA-256 `b82abe824f742699f752fdeba6f45e416285e285571cb455e2eb6f64db79b748`) with `scripts/generate_rendered_gt_bench.py --num-scenes 40 --seed 42`. The manifest has SHA-256 `42cad3e5df7de9820935783478d4e62cce86f78aba03a40dc4999eb17dfa806c`.

40 simulated scenes, 20 with two RGB views and 20 with three. The manifest records analytic camera poses and landmark positions. Those annotations are used for scoring only. The measured subset for any geometry statistic excludes unmatched entities or unavailable transforms; those counts must accompany the metric. This set is a controlled diagnostic, not a real-image benchmark.
