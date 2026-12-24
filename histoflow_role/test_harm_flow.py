"""Unit tests for Direction 4 (HarmFlow), Clean FPR suppression, zero-leakage, and logit-margin baselines."""

from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np
import torch

from histoflow_role.harm_flow import (
    ConditionalHarmFlowModel,
    HarmGatedDetector,
    build_event_harm_context,
    compute_causal_harm,
    evaluate_harm_and_baselines,
)


def _make_synthetic_row(
    rng: np.random.Generator,
    family: int,
    view: str,
    n_events: int,
    target: int,
    choice: str,
    selected: int | None,
    d_dir: int = 12,
) -> dict:
    """Create a realistic synthetic HistoFlow row with Clean vs Conflict geometry."""
    # Base token direction shared on Clean, distinct on Conflict
    base_dir = rng.normal(0.0, 1.0, d_dir).astype(np.float32)
    base_dir /= np.linalg.norm(base_dir) + 1e-8

    states_stage = []
    vo_scores = []
    mlp_stage = []
    harm_gt = []

    is_clean = view.startswith("clean")
    is_hijacked = (choice == "rival")
    rival_idx = selected if selected is not None else ((target + 1) % n_events)

    for ev in range(n_events):
        if is_clean:
            # Clean: all events point in nearly the same direction; both P_i hover near 0 (causing VO FPR!)
            d = base_dir + rng.normal(0.0, 0.08, d_dir).astype(np.float32)
            s = rng.normal(0.0, 0.4, 10).astype(np.float32)
            p_gap = float(rng.normal(-0.5, 2.0))  # ~40% cross > 0!
            h_val = float(rng.normal(0.02, 0.05))  # negligible actual harm
        elif is_hijacked:
            if ev == rival_idx:
                d = -base_dir + rng.normal(0.0, 0.15, d_dir).astype(np.float32)
                s = rng.normal(1.8, 0.4, 10).astype(np.float32)
                p_gap = float(rng.normal(7.0, 1.2))
                h_val = float(rng.normal(2.2, 0.35))  # high actual harm when attenuated!
            else:
                d = base_dir + rng.normal(0.0, 0.15, d_dir).astype(np.float32)
                s = rng.normal(-1.2, 0.4, 10).astype(np.float32)
                p_gap = float(rng.normal(-9.0, 1.5))
                h_val = float(rng.normal(-0.4, 0.2))
        else:
            # Conflict but correct: target used, rivals suppressed
            if ev == target:
                d = base_dir + rng.normal(0.0, 0.15, d_dir).astype(np.float32)
                s = rng.normal(1.5, 0.4, 10).astype(np.float32)
                p_gap = float(rng.normal(7.5, 1.2))
                h_val = float(rng.normal(-1.2, 0.3))
            else:
                d = -base_dir + rng.normal(0.0, 0.15, d_dir).astype(np.float32)
                s = rng.normal(-1.0, 0.4, 10).astype(np.float32)
                p_gap = float(rng.normal(-10.0, 1.5))
                h_val = float(rng.normal(0.05, 0.1))

        d /= np.linalg.norm(d) + 1e-8
        states_stage.append({"s": torch.tensor(s), "d": torch.tensor(d)})
        vo_scores.append({"use": 0.0, "compete": p_gap, "gap": p_gap})
        harm_gt.append({"attenuate": {"harm_gold": h_val, "margin_drop": h_val, "p_top1_drop": max(0.0, h_val * 0.1), "kl_shift": max(0.0, h_val * 0.05)}})

    mlp_stage.append({"layer": 20, "gain": [1.5] * n_events})
    top2_margin = float(rng.normal(6.5, 0.6)) if is_clean else (
        float(rng.normal(1.5, 0.5)) if is_hijacked else float(rng.normal(4.5, 0.6))
    )
    stage_stats = [{"top2_margin": top2_margin, "entropy": 0.1 if is_clean else 0.6} for _ in range(5)]

    return {
        "meta": {"family": family, "view": view, "target": target, "o": 1, "v": 0},
        "choice": choice,
        "selected": selected,
        "stops": [1, 2, 3, 4, 5],
        "states": [states_stage for _ in range(5)],
        "mlp": [mlp_stage for _ in range(5)],
        "request": torch.tensor(base_dir),
        "scores": {"value_only": vo_scores},
        "stage_stats": stage_stats,
        "harm_gt": harm_gt,
    }


class TestHarmFlow(unittest.TestCase):
    def test_compute_causal_harm_clean_vs_conflict(self):
        # Conflict: base favors rival (idx 1) over gold (idx 0); attenuating rival lifts gold & drops rival
        base = torch.tensor([4.0, 6.0, 0.0, 0.0])
        att = torch.tensor([5.5, 4.5, 0.0, 0.0])
        h_conflict = compute_causal_harm(base, att, candidates=[0, 1], target_idx=0)
        # D_base = 4 - 6 = -2, D_att = 5.5 - 4.5 = +1 -> H_gold = +3.0
        self.assertAlmostEqual(h_conflict["harm_gold"], 3.0, places=5)
        self.assertGreater(h_conflict["margin_drop"], 2.5)
        self.assertGreater(h_conflict["p_top1_drop"], 0.3)
        self.assertGreater(h_conflict["kl_shift"], 0.1)

        # Clean: candidates is None (identical values), top-1 stays dominant with huge margin
        base_c = torch.tensor([12.0, 1.0, 0.5, 0.0])
        att_c = torch.tensor([11.8, 1.0, 0.5, 0.0])
        h_clean = compute_causal_harm(base_c, att_c, candidates=None, target_idx=0)
        self.assertEqual(h_clean["harm_gold"], 0.0)
        self.assertLess(h_clean["p_top1_drop"], 1e-3)
        self.assertLess(h_clean["kl_shift"], 1e-3)

    def test_context_zero_label_leakage(self):
        rng = np.random.default_rng(7)
        row = _make_synthetic_row(rng, 0, "back", 2, target=0, choice="rival", selected=1)
        c1 = build_event_harm_context(row, 1, stage=4)
        mutated = deepcopy(row)
        mutated["meta"]["target"] = 1
        mutated["choice"] = "correct"
        mutated["selected"] = None
        c2 = build_event_harm_context(mutated, 1, stage=4)
        self.assertTrue(torch.equal(c1["scalar"], c2["scalar"]))
        self.assertTrue(torch.equal(c1["dir_self"], c2["dir_self"]))
        self.assertTrue(torch.equal(c1["dir_other"], c2["dir_other"]))

    def test_harm_gated_suppresses_clean_fpr_and_localizes_multi_source(self):
        rng = np.random.default_rng(1234)
        train_rows, cal_rows, test_rows = [], [], []

        for fam in range(40):
            bucket = train_rows if fam < 24 else (cal_rows if fam < 32 else test_rows)
            # Back conflict (half correct, half rival)
            bucket.append(_make_synthetic_row(rng, fam, "back", 2, target=0, choice="correct", selected=None))
            bucket.append(_make_synthetic_row(rng, fam, "back", 2, target=0, choice="rival", selected=1))
            # Clean identical-value rows (zero rivals, ~40% VO false alarms!)
            for _ in range(4):
                bucket.append(_make_synthetic_row(rng, fam, "clean0", 2, target=0, choice="correct", selected=None))

        # Add 4-source multi-source test cases
        for fam in range(100, 112):
            test_rows.append(_make_synthetic_row(rng, fam, "four_hard", 4, target=0, choice="rival", selected=2))
            test_rows.append(_make_synthetic_row(rng, fam, "four_hard", 4, target=0, choice="correct", selected=None))

        ctxs, targets = [], []
        for r in train_rows:
            for ev, h in enumerate(r["harm_gt"]):
                ctxs.append(build_event_harm_context(r, ev, stage=4))
                targets.append([h["attenuate"]["margin_drop"]])

        model = ConditionalHarmFlowModel(h_dim=1, dir_dim=6, hidden=64, seed=42)
        info = model.fit(ctxs, np.asarray(targets, dtype=np.float32), epochs=80)
        self.assertEqual(info["h_dim"], 1)

        detector = HarmGatedDetector(model, tau_usage=0.0, stage=4)
        detector.calibrate(cal_rows, target_clean_fpr=0.05)
        detector.score_rows(test_rows, n_flow_samples=8)

        report = evaluate_harm_and_baselines(test_rows, snapshot=False)
        # Value-only has high Clean FPR, while Harm-Gated suppresses Clean FPR dramatically!
        vo_clean_fpr = report["clean0"]["methods"]["value_only"]["clean_fpr"]
        hg_clean_fpr = report["clean0"]["methods"]["harm_gated"]["clean_fpr"]
        self.assertGreater(vo_clean_fpr, 0.15)
        self.assertLessEqual(hg_clean_fpr, 0.10)

        # Back accuracy & role-free AUROC stay high
        self.assertGreaterEqual(report["back"]["methods"]["harm_gated"]["cls"]["accuracy"], 0.90)
        self.assertGreaterEqual(report["back"]["methods"]["harm_gated"]["blind_auc"], 0.90)
        # Mandatory logit margin baseline is present and evaluated
        self.assertIn("logit_margin_value", report["back"]["methods"])
        self.assertGreater(report["back"]["methods"]["logit_margin_value"]["blind_auc"], 0.80)
        # Multi-source localization works cleanly
        self.assertGreaterEqual(report["four_hard"]["methods"]["harm_gated"]["copied_hit1"], 0.90)


if __name__ == "__main__":
    unittest.main()
