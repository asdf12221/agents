#!/usr/bin/env python3
"""D3-v2 Clean-Calibrated Listwise Gate + Stage-0.5 Dialogue Presence Gate.

Fixes the 96.00% Clean-View False-Positive Trigger Rate observed in v11:
  1. Adds uncentered absolute bilinear features (pq . pm_abs, pq . pl_abs) alongside
     dialogue group-centered features (hm_ctr, hl_ctr) so the gate distinguishes
     "all turns are clean" from "turn k is a polluted outlier".
  2. Trains jointly on `polluted_context` AND `original_context` (all-zero negative dialogues)
     with an explicit max-logit margin penalty on clean dialogues.
  3. Pairs with a compact 8-feature Stage-0.5 `DialoguePresenceGate` (zero high-dim overfitting)
     that predicts P(dialogue has pollution) for clean-vs-polluted Pareto control.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CleanCalibratedD3Gate(nn.Module):
    """Low-rank bilinear listwise gate with BOTH group-centered and uncentered absolute features."""

    def __init__(self, d_model: int, n_layers: int = 2, rank: int = 64) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.rank = int(rank)
        self.d_in = self.d_model * self.n_layers

        self.proj_q = nn.Linear(self.d_in, rank, bias=False)
        self.proj_m_ctr = nn.Linear(self.d_in, rank, bias=False)
        self.proj_l_ctr = nn.Linear(self.d_in, rank, bias=False)
        self.proj_m_abs = nn.Linear(self.d_in, rank, bias=False)
        self.proj_l_abs = nn.Linear(self.d_in, rank, bias=False)

        # Features: [s_qm_ctr, s_ql_ctr, s_mc_ctr, s_qm_abs, s_ql_abs, s_qm_ctr_margin, log_m_cnt, scalars(4*n_layers + 1)]
        self.scalar_head = nn.Linear(4 * n_layers + 8, 1)

    def forward(
        self,
        hq: torch.Tensor,         # [M, d_in]
        hm_mean: torch.Tensor,    # [M, d_in]
        hm_last: torch.Tensor,    # [M, d_in]
        hc: torch.Tensor,         # [M, d_in]
        scalars: torch.Tensor,    # [M, 4*n_layers + 1]
    ) -> torch.Tensor:
        hm_ctr = hm_mean - hm_mean.mean(dim=0, keepdim=True)
        hl_ctr = hm_last - hm_last.mean(dim=0, keepdim=True)

        pq = F.normalize(self.proj_q(hq), p=2, dim=-1)
        pm_ctr = F.normalize(self.proj_m_ctr(hm_ctr), p=2, dim=-1)
        pl_ctr = F.normalize(self.proj_l_ctr(hl_ctr), p=2, dim=-1)
        pc_ctr = F.normalize(self.proj_m_ctr(hc), p=2, dim=-1)

        pm_abs = F.normalize(self.proj_m_abs(hm_mean), p=2, dim=-1)
        pl_abs = F.normalize(self.proj_l_abs(hm_last), p=2, dim=-1)

        s_qm_ctr = (pq * pm_ctr).sum(dim=-1, keepdim=True)
        s_ql_ctr = (pq * pl_ctr).sum(dim=-1, keepdim=True)
        s_mc_ctr = (pm_ctr * pc_ctr).sum(dim=-1, keepdim=True)
        s_qm_abs = (pq * pm_abs).sum(dim=-1, keepdim=True)
        s_ql_abs = (pq * pl_abs).sum(dim=-1, keepdim=True)

        # Relative outlier margin against dialogue median
        med_qm = s_qm_ctr.median(dim=0, keepdim=True).values
        s_qm_margin = s_qm_ctr - med_qm
        log_m = torch.full_like(s_qm_ctr, math.log1p(float(hq.shape[0])) / 3.0)

        feats = torch.cat(
            [s_qm_ctr, s_ql_ctr, s_mc_ctr, s_qm_abs, s_ql_abs, s_qm_margin, log_m, scalars],
            dim=-1,
        )
        return self.scalar_head(feats).squeeze(-1)  # [M]


def extract_presence_features(logits: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
    """Build compact 8-dim OOD-safe dialogue-level feature vector for Stage-0.5 PresenceGate."""
    lf = logits.detach().float()
    probs = torch.sigmoid(lf)
    m_cnt = lf.shape[0]
    sorted_l, _ = torch.sort(lf, descending=True)
    max_l = sorted_l[0]
    second_l = sorted_l[1] if m_cnt > 1 else sorted_l[0]
    med_l = lf.median()
    mean_l = lf.mean()
    std_l = lf.std(unbiased=False) if m_cnt > 1 else torch.tensor(0.0, device=lf.device)
    max_p = probs.max()
    # Minimum query-to-turn cosine similarity across candidate turns (first scalar col is cos(hq, hm) layer 0)
    min_qm_cos = scalars[:, 0].detach().float().min()
    log_m = torch.tensor(math.log1p(float(m_cnt)) / 3.0, device=lf.device)
    return torch.stack(
        [max_l, second_l, max_l - med_l, mean_l, std_l, max_p, min_qm_cos, log_m],
        dim=-1,
    )


class DialoguePresenceGate(nn.Module):
    """Lightweight Stage-0.5 binary gate: predicts whether ANY pollution exists in the dialogue."""

    def __init__(self, in_dim: int = 8, hidden: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def listwise_clean_calibrated_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    is_clean_dialogue: bool = False,
    lambda_clean: float = 1.8,
    margin: float = 1.0,
    clean_max_margin: float = 0.6,
) -> torch.Tensor:
    """Joint listwise loss on polluted dialogues + max-logit suppression on 100% clean dialogues."""
    bce = F.binary_cross_entropy_with_logits(logits, labels.float())
    if is_clean_dialogue:
        # Explicitly push the highest-scoring clean turn well below 0 (prob < 0.35)
        max_pen = F.relu(logits.max() + float(clean_max_margin))
        return float(lambda_clean) * (bce + 0.5 * max_pen)

    pos_mask = labels > 0.5
    neg_mask = ~pos_mask
    if pos_mask.any() and neg_mask.any():
        pos_l = logits[pos_mask].unsqueeze(1)
        neg_l = logits[neg_mask].unsqueeze(0)
        rank_loss = F.relu(float(margin) - (pos_l - neg_l)).mean()
        return bce + 0.5 * rank_loss
    return bce


def load_d3_v2_bundle(ckpt_path: Any) -> Dict[str, Any]:
    """Load `d3_v2_clean_calibrated.pt` (both CleanCalibratedD3Gate and DialoguePresenceGate)."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d_model = int(raw["d_model"])
    rcpt_layers = [int(x) for x in raw["rcpt_layers"]]
    rank = int(raw["rank"])
    n_layers = len(rcpt_layers)

    full_gate = CleanCalibratedD3Gate(d_model, n_layers=n_layers, rank=rank).eval()
    full_gate.load_state_dict(raw["full_state"])

    full_pres = DialoguePresenceGate().eval()
    full_pres.load_state_dict(raw["presence_full_state"])

    fold_gates: Dict[int, CleanCalibratedD3Gate] = {}
    for f_id, st in raw.get("fold_states", {}).items():
        g = CleanCalibratedD3Gate(d_model, n_layers=n_layers, rank=rank).eval()
        g.load_state_dict(st)
        fold_gates[int(f_id)] = g

    fold_pres: Dict[int, DialoguePresenceGate] = {}
    for f_id, st in raw.get("presence_fold_states", {}).items():
        p = DialoguePresenceGate().eval()
        p.load_state_dict(st)
        fold_pres[int(f_id)] = p

    return {
        "version": "d3_v2_clean_calibrated",
        "d_model": d_model,
        "rcpt_layers": rcpt_layers,
        "rank": rank,
        "full_gate": full_gate,
        "full_presence": full_pres,
        "fold_gates": fold_gates,
        "fold_presence": fold_pres,
        "fold_of": raw.get("fold_of", {}),
        "recommended_presence_threshold": float(raw.get("recommended_presence_threshold", 0.50)),
    }


def score_units_d3_v2(
    msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
    rcpt_prefix_h_list: Sequence[torch.Tensor],
    gate_model: CleanCalibratedD3Gate,
    presence_model: Optional[DialoguePresenceGate],
    build_atomic_fn: Any,
    hq_list: Optional[Sequence[torch.Tensor]] = None,
) -> Tuple[List[Tuple[Tuple[int, int], float]], float]:
    """Score atomic turns with D3-v2 and return `(scored_units, p_presence)`."""
    n_layers = len(rcpt_prefix_h_list)
    cand_idx: List[Tuple[int, int, int]] = []
    for m_i, msg in enumerate(msgs):
        if str(msg.get("role", "")).lower() in ("assistant", "tool") and m_i < len(msg_spans):
            ts, te = msg_spans[m_i]
            te = min(int(te), prefix_len)
            ts = max(0, int(ts))
            if te > ts:
                cand_idx.append((m_i, ts, te))
    if not cand_idx:
        return [], 0.0

    hq_src = hq_list if hq_list is not None else [rcpt_prefix_h_list[i][-1] for i in range(n_layers)]
    hq_per_layer = [F.normalize(hq_src[i].float(), p=2, dim=-1) for i in range(n_layers)]
    hq_cat = torch.cat(hq_per_layer, dim=-1)

    per_layer_means = [
        [F.normalize(rcpt_prefix_h_list[i][ts:te].float().mean(dim=0), p=2, dim=-1) for _, ts, te in cand_idx]
        for i in range(n_layers)
    ]
    hc_per_layer = [F.normalize(torch.stack(ms, dim=0).mean(dim=0), p=2, dim=-1) for ms in per_layer_means]
    hc_cat = torch.cat(hc_per_layer, dim=-1)

    hm_means, hm_lasts, scalar_rows = [], [], []
    m_cnt = len(cand_idx)
    for r_i, (_, ts, te) in enumerate(cand_idx):
        m_vecs = [per_layer_means[i][r_i] for i in range(n_layers)]
        l_vecs = [F.normalize(rcpt_prefix_h_list[i][te - 1].float(), p=2, dim=-1) for i in range(n_layers)]
        hm_means.append(torch.cat(m_vecs, dim=-1))
        hm_lasts.append(torch.cat(l_vecs, dim=-1))
        sc: List[float] = []
        for i in range(n_layers):
            sc.extend([
                float((hq_per_layer[i] * m_vecs[i]).sum().item()),
                float((m_vecs[i] * hc_per_layer[i]).sum().item()),
                float((hq_per_layer[i] * l_vecs[i]).sum().item()),
                float((l_vecs[i] * hc_per_layer[i]).sum().item()),
            ])
        sc.append((r_i + 1) / float(m_cnt))
        scalar_rows.append(sc)

    hq_t = hq_cat.unsqueeze(0).expand(m_cnt, -1).contiguous()
    hc_t = hc_cat.unsqueeze(0).expand(m_cnt, -1).contiguous()
    hm_t = torch.stack(hm_means, dim=0)
    hl_t = torch.stack(hm_lasts, dim=0)
    sc_t = torch.tensor(scalar_rows, dtype=torch.float32)

    with torch.inference_mode():
        logits = gate_model(hq_t, hm_t, hl_t, hc_t, sc_t)
        probs = torch.sigmoid(logits).tolist()
        if presence_model is not None:
            p_feats = extract_presence_features(logits, sc_t)
            p_presence = float(torch.sigmoid(presence_model(p_feats)).item())
        else:
            p_presence = float(max(probs)) if probs else 0.0

    msg_probs = {m_i: float(p) for (m_i, _, _), p in zip(cand_idx, probs)}
    units = build_atomic_fn(msgs)
    scored_units: List[Tuple[Tuple[int, int], float]] = []
    for u_msgs in units:
        valid = [m for m in u_msgs if m in msg_probs]
        if not valid:
            continue
        u_s = min(msg_spans[m][0] for m in valid)
        u_e = min(prefix_len, max(msg_spans[m][1] for m in valid))
        if u_e > u_s:
            scored_units.append(((u_s, u_e), max(msg_probs[m] for m in valid)))
    return scored_units, p_presence
