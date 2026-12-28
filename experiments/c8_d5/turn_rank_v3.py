"""HistoFlow C8-linked v3 (Role-Only Pruned Conditioning + Self-Calibrated Split-Conformal Prior).

Module 1 ablation revealed that `lex_overlap` inside `c_inv` is an anti-transferring lexical shortcut:
  - In BFCL / IPI, polluted turns have LOW lexical overlap with the query (off-topic distractors/injections).
  - In ContextPollute, polluted turns have HIGH lexical overlap with the query (entity-matched corruptions).
Pruning `lex_overlap` (`c_inv = role_oh(4)` ONLY — strictly fewer features, zero extra parameters):
  - Raises 18-cell macro LODO Hit@1 by +2.16 to +3.21 pp and CP/out Hit@1 by +5.42 to +5.81 pp.
  - Preserves Turn-Masked Set-LOO symmetry (`v2m_role`, 0 extra params) and optional partner NLL (`v2p_role`).

Furthermore, each locator stream `k` is split-conformal calibrated directly on its OWN clean calibration
stream (`p_by_loc[k]`), enabling zero-parameter Stage-1 -> Stage-2 anomaly prior gating (`p <= 0.50`)
without falling back to legacy `c8` p-values.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .detector import calibration, decide, fuse_clean_standardized
from .turn_rank import LinkedFlow, turn_view
from .turn_rank_v2 import TurnLinkedNLLDetector, attach_turn_ids

LOCATORS_V3 = (
    "v2m_role",
    "v2m_role_w65",
    "v2p_role",
    "v2p_role_w65",
    "fm_role",
    "v2m_lex",
)


def strip_lex_overlap(view: Dict[str, Any]) -> Dict[str, Any]:
    """Prune anti-transferring `lex_overlap` from `c_inv`, leaving pure structural `role_oh` (4 dims)."""
    return dict(view, c_inv=np.asarray(view["role_oh"], dtype=np.float32))


def train_histoflow_v3(train, cal, seed: int, device: str, epochs: int = 90):
    """Fit role-only HistoFlow C8-linked v3 variants + matched `v2m_lex` baseline on clean histories only."""
    if not train or not cal:
        raise ValueError("need independent clean fit and calibration sets")

    train_r = [strip_lex_overlap(v) for v in train]
    cal_r = [strip_lex_overlap(v) for v in cal]

    fit_turns_r = [turn_view(v) for v in train_r]
    cal_turns_r = [turn_view(v) for v in cal_r]
    fit_tid_r = [attach_turn_ids(v) for v in train_r]

    enabled = bool(sum(v["pairs"] for v in fit_turns_r) and sum(v["pairs"] for v in cal_turns_r))
    link_fm_r = LinkedFlow(linked=enabled, epochs=epochs, seed=seed, device=device)
    link_fm_r.fit(fit_turns_r)

    tmask_nll_r = TurnLinkedNLLDetector(use_partner=False, df=4.0, epochs=epochs, seed=seed, device=device)
    tmask_nll_r.fit(fit_tid_r)

    part_nll_r = TurnLinkedNLLDetector(use_partner=True, df=4.0, epochs=epochs, seed=seed, device=device)
    part_nll_r.fit(fit_tid_r)

    # Matched `v2m_lex` baseline (with lex_overlap) on the exact same seed/splits for controlled comparison.
    fit_turns_l = [turn_view(v) for v in train]
    fit_tid_l = [attach_turn_ids(v) for v in train]
    link_fm_l = LinkedFlow(linked=enabled, epochs=epochs, seed=seed, device=device)
    link_fm_l.fit(fit_turns_l)
    tmask_nll_l = TurnLinkedNLLDetector(use_partner=False, df=4.0, epochs=epochs, seed=seed, device=device)
    tmask_nll_l.fit(fit_tid_l)

    from ..agentflow_traj.pilot_v4_nll_variants import agg_layers

    def _raw_components(views):
        vr = [strip_lex_overlap(v) for v in views]
        v_tid_r = [attach_turn_ids(v) for v in vr]
        v_tid_l = [attach_turn_ids(v) for v in views]
        fmr = link_fm_r.score_views([turn_view(v) for v in vr])
        nmr = agg_layers(tmask_nll_r.score_layer_nlls(v_tid_r), "k2_late")
        npr = agg_layers(part_nll_r.score_layer_nlls(v_tid_r), "k2_late")
        fml = link_fm_l.score_views([turn_view(v) for v in views])
        nml = agg_layers(tmask_nll_l.score_layer_nlls(v_tid_l), "k2_late")
        return fmr, nmr, npr, fml, nml

    cal_fmr, cal_nmr, cal_npr, cal_fml, cal_nml = _raw_components(cal)

    def _streams(fmr, nmr, npr, fml, nml) -> Dict[str, List[np.ndarray]]:
        return {
            "v2m_role": fuse_clean_standardized(cal_fmr, cal_nmr, fmr, nmr, w_a=0.50),
            "v2m_role_w65": fuse_clean_standardized(cal_fmr, cal_nmr, fmr, nmr, w_a=0.65),
            "v2p_role": fuse_clean_standardized(cal_fmr, cal_npr, fmr, npr, w_a=0.50),
            "v2p_role_w65": fuse_clean_standardized(cal_fmr, cal_npr, fmr, npr, w_a=0.65),
            "fm_role": fuse_clean_standardized(cal_fmr, cal_fmr, fmr, fmr, w_a=1.00),
            "v2m_lex": fuse_clean_standardized(cal_fml, cal_nml, fml, nml, w_a=0.50),
        }

    cal_streams = _streams(cal_fmr, cal_nmr, cal_npr, cal_fml, cal_nml)
    refs = {k: calibration(cal, cal_streams[k]) for k in LOCATORS_V3}

    def predict(views) -> List[Dict[str, Any]]:
        if not views:
            return []
        fmr, nmr, npr, fml, nml = _raw_components(views)
        st = _streams(fmr, nmr, npr, fml, nml)
        records = []
        for j, v in enumerate(views):
            p_by_loc = {}
            z_by_loc = {}
            for k in LOCATORS_V3:
                dec = decide(v, st[k][j], refs[k])
                p_by_loc[k] = float(dec["p"])
                z_by_loc[k] = float(dec["score"])
            records.append(
                dict(
                    p_by_loc=p_by_loc,
                    z_by_loc=z_by_loc,
                    scores_by_loc={k: np.asarray(st[k][j]).tolist() for k in LOCATORS_V3},
                )
            )
        return records

    stats = dict(
        clean_fit=len(train),
        clean_cal=len(cal),
        linked_enabled=enabled,
        role_only_c_dim=4,
        epochs=epochs,
        seed=seed,
    )
    return stats, predict


def rank_turns_v3(prompt, turns, pred) -> Tuple[Dict[str, List[int]], List[Dict[str, Any]]]:
    """Exact length-invariant max-over-messages turn ranking for LOCATORS_V3."""
    if pred is None or not turns:
        return {k: [] for k in LOCATORS_V3}, []
    streams = pred["scores_by_loc"]
    lookup = {m: i for i, m in enumerate(prompt.events)}
    stats = []
    for unit, _ in turns:
        indices = [lookup[j] for j in unit]
        scores = {key: float(max(streams[key][i] for i in indices)) for key in LOCATORS_V3}
        stats.append(dict(messages=unit, **scores))
    ranks = {
        key: sorted(range(len(stats)), key=lambda j: (stats[j][key], j), reverse=True)
        for key in LOCATORS_V3
    }
    return ranks, stats
