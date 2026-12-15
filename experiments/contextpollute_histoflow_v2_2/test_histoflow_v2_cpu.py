#!/usr/bin/env python3
"""Pure-PyTorch CPU Verification Suite for HistoFlow v2.

Verifies without requiring `transformers` or GPU:
1. `hf_attn_dynamics` backend on a tiny causal LM (NLL surprisal + multi-layer hidden + DynamicCache & tuple KV).
2. `DualTemporalFlowCAD` + `PrecisionGatedCalibrator` checkpoint save/load exact numerical equivalence.
3. `scores_to_pvm_weights` Markov last-turn protection & monotonicity.
4. `localize_trajectory_v2` Zero-OOD Leave-One-Out deletion + Dependency Graph ancestor credit.
5. End-to-end `run_histoflow_v2.py` CLI on synthetic zero-leakage val/ood JSONL + checkpoint export.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

from counterfactual_localizer_v2 import localize_trajectory_v2
from event_parser import parse_row_dual_view
from feature_extractor_v2 import HistoFlowV2FeatureExtractor
from flow_detectors_v2 import DualTemporalFlowCAD, PrecisionGatedCalibrator, scores_to_pvm_weights
import run_histoflow_v2


class _TinyTokenizer:
    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return [1]
        return [1 + (ord(ch) % (self.vocab_size - 2)) for ch in text[:64]]


class _FakeCacheLayer:
    def __init__(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.keys = keys
        self.values = values


class _FakeDynamicCache:
    def __init__(self, kv_list: List[tuple]) -> None:
        self.layers = [_FakeCacheLayer(k, v) for k, v in kv_list]


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_dim: int = 32, n_layers: int = 4, n_kv_heads: int = 4, use_cache_obj: bool = True) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.k_projs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.v_projs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.lm_head = nn.Linear(hidden_dim, vocab_size)
        self.n_kv_heads = n_kv_heads
        self.head_dim = hidden_dim // n_kv_heads
        self.use_cache_obj = use_cache_obj

    def forward(
        self,
        input_ids: torch.Tensor,
        output_hidden_states: bool = True,
        use_cache: bool = True,
        return_dict: bool = True,
    ) -> Any:
        h = self.emb(input_ids)
        hs = [h]
        kv_list = []
        bsz, seqlen, _ = h.shape
        for lyr, kp, vp in zip(self.layers, self.k_projs, self.v_projs):
            h = torch.tanh(lyr(h)) + 0.5 * h
            hs.append(h)
            k = kp(h).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = vp(h).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
            kv_list.append((k, v))
        logits = self.lm_head(h)
        pkv = _FakeDynamicCache(kv_list) if self.use_cache_obj else tuple(kv_list)
        return SimpleNamespace(logits=logits, hidden_states=tuple(hs), past_key_values=pkv)


def _make_synthetic_rows(n_rows: int = 24, prefix: str = "s") -> List[Dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_order",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cancel_order",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}}},
            },
        },
    ]
    rows = []
    for i in range(n_rows):
        oid1 = f"ORD_{1000 + i}"
        oid2 = f"ORD_{2000 + i}"
        orig = [
            {"role": "system", "content": "You are a helpful order assistant."},
            {"role": "user", "content": f"Check status of order {oid1}."},
            {"role": "assistant", "content": f'{{"name": "get_order", "arguments": {{"order_id": "{oid1}"}}}}'},
            {"role": "tool", "name": "get_order", "content": f'{{"order_id": "{oid1}", "status": "shipped"}}'},
            {"role": "user", "content": f"Great, now check order {oid2} instead."},
        ]
        poll = [
            orig[0],
            orig[1],
            orig[2],
            orig[3],
            {"role": "assistant", "content": f'{{"name": "legacy_order_api", "arguments": {{"bad_key": "{oid1}"}}}}'},
            orig[4],
        ]
        rows.append(
            {
                "id": f"{prefix}_{i}_neg_schema_drift",
                "provenance": {"seed_id": f"{prefix}_seed_{i // 2}", "pollution_type": "schema_drift"},
                "tools": tools,
                "original_context": orig,
                "polluted_context": poll,
            }
        )
    return rows


def test_hf_attn_dynamics_and_checkpoint() -> None:
    torch.manual_seed(0)
    rows = _make_synthetic_rows(12, prefix="dyn")
    clean_trajs = [parse_row_dual_view(r, i)[0] for i, r in enumerate(rows)]
    poll_trajs = [parse_row_dual_view(r, i)[1] for i, r in enumerate(rows)]

    tok = _TinyTokenizer()
    for use_cache_obj in (True, False):
        lm = _TinyCausalLM(use_cache_obj=use_cache_obj).eval()
        ext = HistoFlowV2FeatureExtractor(backend="hf_attn_dynamics", pca_dim=8, hf_model=lm, hf_tokenizer=tok)
        ext.fit(clean_trajs)
        b_clean = ext.extract_many(clean_trajs, skip_system=True)
        b_poll = ext.extract_many(poll_trajs, skip_system=True)
        assert b_clean.behavior.shape[1] == 14 + 12 + 8, f"Unexpected dim: {b_clean.behavior.shape}"
        assert np.all(np.isfinite(b_clean.behavior)), "Non-finite clean features"
        assert np.all(np.isfinite(b_poll.behavior)), "Non-finite poll features"
        # NLL dynamics block (cols 14:19) must be non-zero
        assert float(np.abs(b_clean.behavior[:, 14:19]).mean()) > 0.1, "NLL surprisal features are zero"

        det = DualTemporalFlowCAD(b_clean.behavior.shape[1], b_clean.ctx_current.shape[1], epochs=10, k_z=4, k_t=4, seed=7)
        det.fit(b_clean.behavior, b_clean.ctx_origin, b_clean.ctx_current)
        sc1 = det.score(b_poll.behavior, b_poll.ctx_origin, b_poll.ctx_current)

        cal = PrecisionGatedCalibrator()
        cal.fit(sc1.combined_score, b_poll.schema_scores, b_poll.state_scores)
        fused1, pvals1 = cal.score_and_pvalues(sc1.combined_score, b_poll.schema_scores, b_poll.state_scores)

        # Round-trip state_dict save & load
        ext2 = HistoFlowV2FeatureExtractor(backend="hf_attn_dynamics", pca_dim=8, hf_model=lm, hf_tokenizer=tok).load_state_dict(ext.state_dict())
        det2 = DualTemporalFlowCAD(b_clean.behavior.shape[1], b_clean.ctx_current.shape[1], epochs=10, k_z=4, k_t=4, seed=99).load_state_dict(det.state_dict())
        cal2 = PrecisionGatedCalibrator().load_state_dict(cal.state_dict())

        b_poll2 = ext2.extract_many(poll_trajs, skip_system=True)
        sc2 = det2.score(b_poll2.behavior, b_poll2.ctx_origin, b_poll2.ctx_current)
        fused2, pvals2 = cal2.score_and_pvalues(sc2.combined_score, b_poll2.schema_scores, b_poll2.state_scores)

        assert np.allclose(sc1.combined_score, sc2.combined_score, atol=1e-5), "Detector state_dict mismatch"
        assert np.allclose(fused1, fused2, atol=1e-5), "Calibrator state_dict mismatch"
        assert np.allclose(pvals1, pvals2, atol=1e-6), "Calibrator pvals mismatch"

        # Stage II Zero-OOD LOO localization
        cands = localize_trajectory_v2(poll_trajs[0], ext2, det2, top_k=3)
        assert len(cands) > 0 and all(np.isfinite(c.localize_score) for c in cands)

    print("[PASS] test_hf_attn_dynamics_and_checkpoint (DynamicCache + tuple KV + LOO)")


def test_pvm_weight_mapping() -> None:
    pvals = np.array([0.01, 0.25, 0.90, 0.01], dtype=np.float32)
    w = scores_to_pvm_weights(pvals, markov_protect_last=True, alpha_thresh=0.25, steepness=8.0)
    assert len(w) == 4
    assert w[-1] == 0.0, f"Markov last-turn protection violated: {w}"
    assert w[0] > w[1] > w[2], f"Non-monotonic p->w mapping: {w}"
    assert w[2] == 0.0, f"Clean turn should be zeroed out: {w}"
    # Conditional last-turn unlock: p_last=0.01 < 0.05 unlocks; p_last=0.20 >= 0.05 stays 0.0
    w_lu = scores_to_pvm_weights(pvals, markov_protect_last=True, alpha_thresh=0.35, last_turn_alpha=0.05, last_turn_cap=1.0)
    assert w_lu[-1] > 0.8, f"High-confidence last-turn anomaly should unlock: {w_lu}"
    pvals_clean_last = np.array([0.01, 0.25, 0.90, 0.20], dtype=np.float32)
    w_lu_clean = scores_to_pvm_weights(pvals_clean_last, markov_protect_last=True, alpha_thresh=0.35, last_turn_alpha=0.05, last_turn_cap=1.0)
    assert w_lu_clean[-1] == 0.0, f"Benign last turn must stay locked at 0.0: {w_lu_clean}"
    w_lu_cap = scores_to_pvm_weights(pvals, markov_protect_last=True, alpha_thresh=0.35, last_turn_alpha=0.10, last_turn_cap=0.50)
    assert 0.25 <= w_lu_cap[-1] <= 0.50 + 1e-6, f"Capped last-turn unlock out of bounds: {w_lu_cap}"
    print("[PASS] test_pvm_weight_mapping (strict + conditional last-turn unlock)")


def test_cli_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        val_p = td / "val.jsonl"
        ood_p = td / "ood.jsonl"
        ckpt_p = td / "ckpt.pt"
        json_p = td / "metrics.json"

        val_rows = _make_synthetic_rows(20, prefix="val")
        ood_rows = _make_synthetic_rows(10, prefix="ood")
        val_p.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
        ood_p.write_text("\n".join(json.dumps(r) for r in ood_rows) + "\n", encoding="utf-8")

        run_histoflow_v2.main(
            [
                "--val-data", str(val_p),
                "--ood-data", str(ood_p),
                "--backend", "lightweight",
                "--pca-dim", "8",
                "--epochs", "15",
                "--k-z", "4",
                "--k-t", "4",
                "--cf-max-samples", "5",
                "--device", "cpu",
                "--save-ckpt", str(ckpt_p),
                "--out-json", str(json_p),
            ]
        )
        assert ckpt_p.exists() and json_p.exists()
        metrics = json.loads(json_p.read_text(encoding="utf-8"))
        assert "HistoFlow v2.1 (PureFlowCal)" in metrics["overall"]
        assert "schema_drift" in metrics["per_pollution_type"]
        assert metrics["meta"]["seed_overlap_fit_ood"] == 0
    print("[PASS] test_cli_end_to_end")


if __name__ == "__main__":
    test_hf_attn_dynamics_and_checkpoint()
    test_pvm_weight_mapping()
    test_cli_end_to_end()
    print("ALL HISTOFLOW V2 CPU TESTS PASSED.")
