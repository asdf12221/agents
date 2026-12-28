"""Symmetrically Turn-Masked & Partner-Linked HistoFlow C8-linked v2.

Fixes the structural asymmetry in `turn_rank.py`:
  - `LinkedFlow` excludes the full atomic interaction turn T_i from the sibling reference pool
    and conditions on the partner trajectory.
  - Original `DepthNLLDetector(use_set_loo=True)` masked only `j == i`, allowing a polluted tool
    call and its polluted tool reply inside the same turn T_i to attend to each other in Set-LOO.
  - `TurnLinkedNLLDetector(use_partner=False)` (`c8_linked_v2m`): replaces `eye` with `same_turn`
    (`turn_id[j] == turn_id[i]`) — zero extra parameters, zero extra inference cost.
  - `TurnLinkedNLLDetector(use_partner=True)` (`c8_linked_v2p`): adds explicit partner residual
    trajectory conditioning (`partner_w @ (Z - R)`) symmetrically matching `LinkedFlow`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..agentflow_traj.data_native import ROLES
from ..agentflow_traj.models_traj import _robust_stats
from ..agentflow_traj.pilot_v4_nll_variants import _MVTHead, agg_layers
from ..d5_replay.legacy import build_atomic_tool_turns
from .detector import (
    calibration,
    decide,
    fit_components,
    fuse_clean_standardized,
)
from .turn_rank import LinkedFlow, turn_view

LOCATORS_V2 = (
    "c8",
    "c8_linked",
    "c8_linked_v2m",
    "c8_linked_v2p",
    "fm_linked",
    "nll_orig",
    "nll_tmask",
    "nll_linked",
)


def attach_turn_ids(view: Dict[str, Any]) -> Dict[str, Any]:
    """Attach integer atomic turn IDs and partner weights to a sweetspot view (non-mutating)."""
    roles = np.argmax(view["role_oh"], axis=1)
    groups = build_atomic_tool_turns([{"role": ROLES[i]} for i in roles])
    n = len(roles)
    tid = np.arange(n, dtype=np.int64)
    partner_w = np.zeros((n, n), dtype=np.float32)
    present = np.zeros((n, 1), dtype=np.float32)
    for gid, unit in enumerate(groups):
        for i in unit:
            tid[i] = gid
        if len(unit) >= 2:
            call = unit[0]
            reps = unit[1:]
            for r in reps:
                partner_w[call, r] = 1.0 / len(reps)
                partner_w[r, call] = 1.0
            present[unit] = 1.0
    return dict(view, turn_id=tid, partner_w=partner_w, partner_present=present)


class _TurnLinkedLOOMVTNet(nn.Module):
    """`_TrajSetLOOMVTNet` with full-turn LOO masking (`turn_id[j] == turn_id[i]`)
    and optional partner residual trajectory conditioning."""

    def __init__(
        self, k_steps: int, d_feat: int, c_dim: int, h_dim: int = 48, *, use_partner: bool = False, full_cov: bool = True
    ) -> None:
        super().__init__()
        self.k_steps = k_steps
        self.d_feat = d_feat
        self.h_dim = h_dim
        self.use_partner = use_partner
        self.ev_enc = nn.Sequential(
            nn.Conv1d(d_feat + c_dim, h_dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, h_dim),
            nn.SiLU(),
            nn.Conv1d(h_dim, h_dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, h_dim),
            nn.SiLU(),
        )
        self.q_proj = nn.Linear(c_dim, h_dim)
        self.k_proj = nn.Linear(h_dim + c_dim, h_dim)
        self.v_proj = nn.Linear(h_dim, h_dim)
        self.ref_corr = nn.Linear(h_dim, d_feat)

        p_dim = d_feat if use_partner else 0
        c_extra = 1 if use_partner else 0
        self.start = nn.Parameter(torch.zeros(1, 1, d_feat + h_dim + p_dim))
        self.gru = nn.GRU(d_feat + h_dim + p_dim, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.register_buffer("d_eye", torch.eye(k_steps))
        self.head = _MVTHead(64 + h_dim + p_dim + c_dim + c_extra + k_steps, d_feat, full_cov=full_cov)

    def forward_batch_nll(
        self,
        z_pad: torch.Tensor,
        c_pad: torch.Tensor,
        valid: torch.Tensor,
        turn_id: torch.Tensor,
        partner_w: torch.Tensor,
        present: torch.Tensor,
        df: float = 4.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, m, k, d = z_pad.shape
        c_k = c_pad.unsqueeze(2).expand(b, m, k, -1)
        h_ev = self.ev_enc(torch.cat([z_pad, c_k], dim=-1).reshape(b * m, k, -1).transpose(1, 2))
        h_ev = h_ev.transpose(1, 2).reshape(b, m, k, self.h_dim)
        h_pool = h_ev.mean(dim=2)

        q = self.q_proj(c_pad)
        kk = self.k_proj(torch.cat([h_pool, c_pad], dim=-1))
        logits = torch.matmul(q, kk.transpose(1, 2)) / math.sqrt(self.h_dim)
        # Mask out invalid slots AND ALL events sharing the same atomic interaction turn T_i.
        same_turn = turn_id.unsqueeze(2) == turn_id.unsqueeze(1)
        key_inv = (~valid).unsqueeze(1) | same_turn
        all_m = key_inv.all(dim=-1, keepdim=True)
        logits = logits.masked_fill(key_inv & (~all_m), -1e9)
        attn = torch.softmax(logits, dim=-1).masked_fill(all_m, 0.0)

        v_depth = self.v_proj(h_ev)
        h_ref = torch.einsum("bij,bjkd->bikd", attn, v_depth)
        r_lin = torch.einsum("bij,bjkd->bikd", attn, z_pad)
        r_pred = r_lin + 0.20 * self.ref_corr(h_ref)

        x_res_all = z_pad - r_pred.detach()
        p_res_all = torch.einsum("bij,bjkd->bikd", partner_w, x_res_all)

        m_flat = valid.reshape(-1)
        z_flat = z_pad.reshape(-1, k, d)[m_flat]
        r_flat = r_pred.reshape(-1, k, d)[m_flat]
        x_res = x_res_all.reshape(-1, k, d)[m_flat]
        aux_loss = F.smooth_l1_loss(r_flat, z_flat)

        hr = h_ref.reshape(-1, k, self.h_dim)[m_flat]
        ci = c_pad.reshape(-1, c_pad.shape[-1])[m_flat]
        if self.use_partner:
            pr = p_res_all.reshape(-1, k, d)[m_flat]
            pres = present.reshape(-1, 1)[m_flat]
            ci = torch.cat([ci, pres], dim=-1)
            seq = torch.cat([x_res, hr, pr], dim=-1)
        else:
            pr = None
            seq = torch.cat([x_res, hr], dim=-1)

        n = x_res.shape[0]
        shifted = torch.cat([self.start.expand(n, 1, -1), seq[:, :-1, :]], dim=1)
        u, _ = self.gru(shifted)
        doh = self.d_eye.unsqueeze(0).expand(n, -1, -1)
        cr = ci.unsqueeze(1).expand(n, k, -1)
        h_head = torch.cat([u, hr, pr, cr, doh], dim=-1) if self.use_partner else torch.cat([u, hr, cr, doh], dim=-1)
        nll_nk = self.head.nll(h_head, x_res, df=df)
        return nll_nk, aux_loss


class TurnLinkedNLLDetector:
    """Clean-only Turn-Masked (optionally Partner-Conditioned) Set-LOO Causal Depth MVT-NLL detector."""

    def __init__(
        self, *, use_partner: bool = False, df: float = 4.0, epochs: int = 90, seed: int = 42, device: str = "cuda"
    ) -> None:
        self.use_partner = use_partner
        self.df = df
        self.epochs = epochs
        self.seed = seed
        self.device = torch.device(device)
        self.stats: Dict[str, Any] = {}
        self.net: _TurnLinkedLOOMVTNet | None = None

    def _collate(self, vs, fit: bool = False):
        if fit:
            za = np.concatenate([v["z_raw"] for v in vs], axis=0)
            ca = np.concatenate([v["c_inv"] for v in vs], axis=0)
            zm, zs = _robust_stats(za.reshape(-1, za.shape[-1]))
            cm, cs = _robust_stats(ca)
            self.stats = {
                "z": (zm, np.maximum(zs, 0.05).astype(np.float32)),
                "c": (cm, np.maximum(cs, 0.05).astype(np.float32)),
            }
        b = len(vs)
        m_max = max(v["z_raw"].shape[0] for v in vs)
        k, d = vs[0]["z_raw"].shape[1], vs[0]["z_raw"].shape[2]
        cd = vs[0]["c_inv"].shape[1]
        zp = np.zeros((b, m_max, k, d), dtype=np.float32)
        cp = np.zeros((b, m_max, cd), dtype=np.float32)
        val = np.zeros((b, m_max), dtype=bool)
        tid = np.full((b, m_max), -1, dtype=np.int64)
        pw = np.zeros((b, m_max, m_max), dtype=np.float32)
        pres = np.zeros((b, m_max, 1), dtype=np.float32)
        for i, v in enumerate(vs):
            mi = v["z_raw"].shape[0]
            zp[i, :mi] = 6.0 * np.tanh((v["z_raw"] - self.stats["z"][0]) / self.stats["z"][1] / 6.0)
            cp[i, :mi] = np.clip((v["c_inv"] - self.stats["c"][0]) / self.stats["c"][1], -6.0, 6.0)
            val[i, :mi] = True
            tid[i, :mi] = v["turn_id"]
            pw[i, :mi, :mi] = v["partner_w"]
            pres[i, :mi] = v["partner_present"]
        return zp, cp, val, tid, pw, pres

    def fit(self, fit_vs) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        zp, cp, val, tid, pw, pres = self._collate(fit_vs, fit=True)
        b, _, k, d = zp.shape
        self.net = _TurnLinkedLOOMVTNet(
            k, d, cp.shape[2], h_dim=48, use_partner=self.use_partner, full_cov=True
        ).to(self.device)
        zt = torch.from_numpy(zp).to(self.device)
        ct = torch.from_numpy(cp).to(self.device)
        vt = torch.from_numpy(val).to(self.device)
        tt = torch.from_numpy(tid).to(self.device)
        wt = torch.from_numpy(pw).to(self.device)
        pt = torch.from_numpy(pres).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(b, generator=gen).to(self.device)
            for s in range(0, b, 32):
                idx = perm[s : s + 32]
                nll_nk, aux = self.net.forward_batch_nll(
                    zt[idx], ct[idx], vt[idx], tt[idx], wt[idx], pt[idx], df=self.df
                )
                loss = nll_nk.mean() + 0.35 * aux
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
            sched.step()
        self.net.eval()

    @torch.inference_mode()
    def score_layer_nlls(self, vs) -> List[np.ndarray]:
        assert self.net is not None
        self.net.eval()
        zp, cp, val, tid, pw, pres = self._collate(vs, fit=False)
        b = zp.shape[0]
        out: List[np.ndarray] = []
        for s in range(0, b, 32):
            e = min(b, s + 32)
            nll_nk, _ = self.net.forward_batch_nll(
                torch.from_numpy(zp[s:e]).to(self.device),
                torch.from_numpy(cp[s:e]).to(self.device),
                torch.from_numpy(val[s:e]).to(self.device),
                torch.from_numpy(tid[s:e]).to(self.device),
                torch.from_numpy(pw[s:e]).to(self.device),
                torch.from_numpy(pres[s:e]).to(self.device),
                df=self.df,
            )
            arr = nll_nk.cpu().numpy()
            pos = 0
            for i in range(e - s):
                mi = int(val[s + i].sum())
                out.append(arr[pos : pos + mi].astype(np.float64))
                pos += mi
        return out


def train_histoflow_v2(train, cal, seed: int, device: str, epochs: int = 90):
    """Fit original C8-linked + Turn-Masked C8-linked v2m + Partner-Linked C8-linked v2p (clean only)."""
    if not train or not cal:
        raise ValueError("need independent clean fit and calibration sets")
    base_fm, orig_nll = fit_components(train, seed, device, epochs)
    fit_turns = [turn_view(v) for v in train]
    cal_turns = [turn_view(v) for v in cal]
    fit_tid = [attach_turn_ids(v) for v in train]

    enabled = bool(sum(v["pairs"] for v in fit_turns) and sum(v["pairs"] for v in cal_turns))
    link_fm = None
    if enabled:
        link_fm = LinkedFlow(linked=True, epochs=epochs, seed=seed, device=device)
        link_fm.fit(fit_turns)
    tmask_nll = TurnLinkedNLLDetector(use_partner=False, df=4.0, epochs=epochs, seed=seed, device=device)
    tmask_nll.fit(fit_tid)
    part_nll = TurnLinkedNLLDetector(use_partner=True, df=4.0, epochs=epochs, seed=seed, device=device)
    part_nll.fit(fit_tid)

    def _components(views):
        v_tid = [attach_turn_ids(v) for v in views]
        n0 = agg_layers(orig_nll.score_layer_nlls(views), "k2_late")
        nt = agg_layers(tmask_nll.score_layer_nlls(v_tid), "k2_late")
        np_ = agg_layers(part_nll.score_layer_nlls(v_tid), "k2_late")
        fm0 = base_fm.score_views(views)
        fml = link_fm.score_views([turn_view(v) for v in views]) if link_fm is not None else fm0
        return fm0, fml, n0, nt, np_

    cal_fm0, cal_fml, cal_n0, cal_nt, cal_np = _components(cal)
    clean_c8 = fuse_clean_standardized(cal_fm0, cal_n0, cal_fm0, cal_n0, w_a=0.5)
    ref = calibration(cal, clean_c8)

    def predict(views) -> List[Dict[str, Any]]:
        if not views:
            return []
        fm0, fml, n0, nt, np_ = _components(views)
        streams = {
            "c8": fuse_clean_standardized(cal_fm0, cal_n0, fm0, n0, w_a=0.5),
            "c8_linked": fuse_clean_standardized(cal_fml, cal_n0, fml, n0, w_a=0.5),
            "c8_linked_v2m": fuse_clean_standardized(cal_fml, cal_nt, fml, nt, w_a=0.5),
            "c8_linked_v2p": fuse_clean_standardized(cal_fml, cal_np, fml, np_, w_a=0.5),
            "fm_linked": fml,
            "nll_orig": n0,
            "nll_tmask": nt,
            "nll_linked": np_,
        }
        records = []
        for j, v in enumerate(views):
            pred = decide(v, streams["c8"][j], ref)
            pred["variants"] = {k: np.asarray(s[j]).tolist() for k, s in streams.items() if k != "c8"}
            records.append(pred)
        return records

    stats = dict(
        clean_fit=len(train),
        clean_cal=len(cal),
        linked_enabled=enabled,
        epochs=epochs,
        seed=seed,
    )
    return stats, predict


def rank_turns_v2(prompt, turns, pred):
    """Exact max-over-messages turn ranking with v2 tie rule for LOCATORS_V2."""
    if pred is None or not turns:
        return {k: [] for k in LOCATORS_V2}, []
    streams = {"c8": pred["scores"], **pred["variants"]}
    lookup = {m: i for i, m in enumerate(prompt.events)}
    stats = []
    for unit, _ in turns:
        indices = [lookup[j] for j in unit]
        scores = {key: float(max(streams[key][i] for i in indices)) for key in LOCATORS_V2}
        stats.append(dict(messages=unit, **scores))
    ranks = {
        key: sorted(range(len(stats)), key=lambda j: (stats[j][key], j), reverse=True)
        for key in LOCATORS_V2
    }
    return ranks, stats
