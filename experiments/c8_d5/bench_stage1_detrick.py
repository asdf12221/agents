#!/usr/bin/env python3
"""Stage 1 De-Tricking Benchmark across ALL 5 models (30 cells: 5 models x 3 benchmarks x in/out).

Tests removing EVERY remaining magic constant / heuristic inside Stage 1 (`turn_rank.py` & `turn_rank_v2.py`):
  1. `turn_view` magic `weight = 0.35 if len(obs) == 1 else 1.0` -> Pure `weight = 1.0` (`no_w35`)
  2. `TurnLinkedNLL` magic `0.20 * self.ref_corr(h_ref)` + `0.35 * aux` -> Pure linear Set-LOO `r_lin` (`pure_nll`)
  3. `agg_layers(..., "k2_late")` (arbitrary drop of checkpoints 0,1) -> Mean over ALL 8 depths (`all_k`)
  4. Single-model pure `fm_role_clean` (NO DepthNLL, NO lex_overlap, NO weight=0.35, NO k2_late, NO fusion!)
     vs `v2m_role_clean` (NO lex_overlap, NO weight=0.35, pure linear NLL, all_k) vs legacy `v2m_lex`!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

ROOT = Path("/home/jingyue/icml2027/projects/steering-agent")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "agentflow_traj"))

from experiments.agentflow_traj.data_native import ROLES
from experiments.agentflow_traj.models_traj import _robust_stats
from experiments.agentflow_traj.pilot_v4_nll_variants import _MVTHead, agg_layers
from experiments.c8_d5.bench_8b_locator import eval_turn_metrics, read_cache_any
from experiments.c8_d5.detector import DS, fuse_clean_standardized
from experiments.c8_d5.turn_rank import LinkedFlow, turn_view
from experiments.c8_d5.turn_rank_v2 import TurnLinkedNLLDetector, attach_turn_ids
from experiments.c8_d5.turn_rank_v3 import strip_lex_overlap
from experiments.d5_replay.legacy import build_atomic_tool_turns


def turn_view_clean(view):
    """Exact `turn_view` with magic `weight = 0.35 if len(obs) == 1` REMOVED (always 1.0!)."""
    z = np.asarray(view["z_raw"], dtype=np.float32)
    roles = np.argmax(view["role_oh"], axis=1)
    groups = build_atomic_tool_turns([{"role": ROLES[i]} for i in roles])
    x, med, mad = (view[k].copy() for k in ("z_diff", "p_med", "p_mad"))
    partner = np.zeros_like(z)
    present = np.zeros((len(z), 1), dtype=np.float32)
    pairs = 0
    for unit in groups:
        if len(unit) < 2:
            continue
        pairs += 1
        outside = np.ones(len(z), dtype=bool)
        outside[unit] = False
        obs = z[outside]
        center = np.median(obs, axis=0) if len(obs) else np.zeros_like(z[0])
        x[unit] = z[unit] - center  # NO magic 0.35 shrinkage!
        for i in unit:
            med[i] = mad[i] = 0
            if len(obs):
                same = roles[outside] == roles[i]
                pool = (obs[same] if same.any() else obs) - center
                med[i] = np.median(pool, axis=0)
                mad[i] = 1.4826 * np.median(np.abs(pool - med[i]), axis=0)
        partner[unit[0]] = x[unit[1:]].mean(axis=0)
        partner[unit[1:]] = x[unit[0]]
        present[unit] = 1
    return dict(view, z_diff=x, p_med=med, p_mad=mad, partner=partner, present=present, pairs=pairs)


class PureLinearTurnNLLNet(nn.Module):
    """Removes magic `0.20 * ref_corr` residual hack and `0.35 * aux` loss from `_TurnLinkedLOOMVTNet`."""

    def __init__(self, k_steps: int, d_feat: int, c_dim: int, h_dim: int = 48) -> None:
        super().__init__()
        self.k_steps, self.d_feat, self.h_dim = k_steps, d_feat, h_dim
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
        self.start = nn.Parameter(torch.zeros(1, 1, d_feat + h_dim))
        self.gru = nn.GRU(d_feat + h_dim, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.register_buffer("d_eye", torch.eye(k_steps))
        self.head = _MVTHead(64 + h_dim + c_dim + k_steps, d_feat, full_cov=True)

    def forward_batch_nll(self, z_pad, c_pad, valid, turn_id, df: float = 4.0):
        b, m, k, d = z_pad.shape
        c_k = c_pad.unsqueeze(2).expand(b, m, k, -1)
        h_ev = self.ev_enc(torch.cat([z_pad, c_k], dim=-1).reshape(b * m, k, -1).transpose(1, 2))
        h_ev = h_ev.transpose(1, 2).reshape(b, m, k, self.h_dim)
        h_pool = h_ev.mean(dim=2)
        q = self.q_proj(c_pad)
        kk = self.k_proj(torch.cat([h_pool, c_pad], dim=-1))
        logits = torch.matmul(q, kk.transpose(1, 2)) / math.sqrt(self.h_dim)
        same_turn = turn_id.unsqueeze(2) == turn_id.unsqueeze(1)
        key_inv = (~valid).unsqueeze(1) | same_turn
        all_m = key_inv.all(dim=-1, keepdim=True)
        logits = logits.masked_fill(key_inv & (~all_m), -1e9)
        attn = torch.softmax(logits, dim=-1).masked_fill(all_m, 0.0)
        h_ref = torch.einsum("bij,bjkd->bikd", attn, self.v_proj(h_ev))
        r_lin = torch.einsum("bij,bjkd->bikd", attn, z_pad)
        m_flat = valid.reshape(-1)
        x_res = (z_pad - r_lin).reshape(-1, k, d)[m_flat]
        hr = h_ref.reshape(-1, k, self.h_dim)[m_flat]
        ci = c_pad.reshape(-1, c_pad.shape[-1])[m_flat]
        n = x_res.shape[0]
        seq = torch.cat([x_res, hr], dim=-1)
        shifted = torch.cat([self.start.expand(n, 1, -1), seq[:, :-1, :]], dim=1)
        u, _ = self.gru(shifted)
        doh = self.d_eye.unsqueeze(0).expand(n, -1, -1)
        cr = ci.unsqueeze(1).expand(n, k, -1)
        return self.head.nll(torch.cat([u, hr, cr, doh], dim=-1), x_res, df=df)


class PureLinearTurnNLL:
    def __init__(self, epochs: int = 90, seed: int = 42, device: str = "cuda"):
        self.epochs, self.seed, self.device = epochs, seed, torch.device(device)
        self.stats: Dict[str, Any] = {}
        self.net = None

    def _collate(self, vs, fit: bool = False):
        if fit:
            za = np.concatenate([v["z_raw"] for v in vs], axis=0)
            ca = np.concatenate([v["c_inv"] for v in vs], axis=0)
            zm, zs = _robust_stats(za.reshape(-1, za.shape[-1]))
            cm, cs = _robust_stats(ca)
            self.stats = {"z": (zm, np.maximum(zs, 0.05).astype(np.float32)), "c": (cm, np.maximum(cs, 0.05).astype(np.float32))}
        b = len(vs)
        m_max = max(v["z_raw"].shape[0] for v in vs)
        k, d, cd = vs[0]["z_raw"].shape[1], vs[0]["z_raw"].shape[2], vs[0]["c_inv"].shape[1]
        zp = np.zeros((b, m_max, k, d), dtype=np.float32)
        cp = np.zeros((b, m_max, cd), dtype=np.float32)
        val = np.zeros((b, m_max), dtype=bool)
        tid = np.full((b, m_max), -1, dtype=np.int64)
        for i, v in enumerate(vs):
            mi = v["z_raw"].shape[0]
            zp[i, :mi] = 6.0 * np.tanh((v["z_raw"] - self.stats["z"][0]) / self.stats["z"][1] / 6.0)
            cp[i, :mi] = np.clip((v["c_inv"] - self.stats["c"][0]) / self.stats["c"][1], -6.0, 6.0)
            val[i, :mi] = True
            tid[i, :mi] = v["turn_id"]
        return zp, cp, val, tid

    def fit(self, fit_vs):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        zp, cp, val, tid = self._collate(fit_vs, fit=True)
        b, _, k, d = zp.shape
        self.net = PureLinearTurnNLLNet(k, d, cp.shape[2], h_dim=48).to(self.device)
        zt, ct, vt, tt = [torch.from_numpy(x).to(self.device) for x in (zp, cp, val, tid)]
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(b, generator=gen).to(self.device)
            for s in range(0, b, 32):
                idx = perm[s : s + 32]
                loss = self.net.forward_batch_nll(zt[idx], ct[idx], vt[idx], tt[idx], df=4.0).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
            sched.step()
        self.net.eval()

    @torch.inference_mode()
    def score_layer_nlls(self, vs):
        self.net.eval()
        zp, cp, val, tid = self._collate(vs, fit=False)
        out = []
        for s in range(0, zp.shape[0], 32):
            e = min(zp.shape[0], s + 32)
            arr = self.net.forward_batch_nll(
                torch.from_numpy(zp[s:e]).to(self.device),
                torch.from_numpy(cp[s:e]).to(self.device),
                torch.from_numpy(val[s:e]).to(self.device),
                torch.from_numpy(tid[s:e]).to(self.device),
                df=4.0,
            ).cpu().numpy()
            pos = 0
            for i in range(e - s):
                mi = int(val[s + i].sum())
                out.append(arr[pos : pos + mi].astype(np.float64))
                pos += mi
        return out


def main():
    device = "cuda:0"
    models = ("qwen3_1.7b", "qwen3_4b", "llama32_3b", "qwen3_8b", "llama31_8b")
    out: Dict[str, Any] = {}
    t0 = time.time()
    for m in models:
        cdir = ROOT / "results/agentflow_traj/caches" / m
        bank = {s: read_cache_any(cdir / f"{s}.pt") for s in DS}
        out[m] = {}
        for target in ("cp", "bfcl", "ipi"):
            out[m][target] = {}
            for reg in ("in", "out"):
                sources = [target] if reg == "in" else [s for s in DS if s != target]
                train = [v for s in sources for v in bank[s]["fit"]]
                cal = [v for s in sources for v in bank[s]["cal"]]
                tr_r = [strip_lex_overlap(v) for v in train]
                cal_r = [strip_lex_overlap(v) for v in cal]

                # 1. Legacy fm_role (has weight=0.35) vs Clean fm_role_clean (NO weight=0.35)
                fm_leg = LinkedFlow(linked=True, epochs=90, seed=42, device=device)
                fm_leg.fit([turn_view(v) for v in tr_r])
                fm_cln = LinkedFlow(linked=True, epochs=90, seed=42, device=device)
                fm_cln.fit([turn_view_clean(v) for v in tr_r])

                # 2. Legacy TurnLinkedNLL (0.20*ref_corr + 0.35*aux + k2_late) vs PureLinearTurnNLL (all_k & k2_late)
                nll_leg = TurnLinkedNLLDetector(use_partner=False, df=4.0, epochs=90, seed=42, device=device)
                nll_leg.fit([attach_turn_ids(v) for v in tr_r])
                nll_pur = PureLinearTurnNLL(epochs=90, seed=42, device=device)
                nll_pur.fit([attach_turn_ids(v) for v in tr_r])

                def _sc(vs):
                    vr = [strip_lex_overlap(v) for v in vs]
                    vt = [attach_turn_ids(v) for v in vr]
                    fl = fm_leg.score_views([turn_view(v) for v in vr])
                    fc = fm_cln.score_views([turn_view_clean(v) for v in vr])
                    nl_k2 = agg_layers(nll_leg.score_layer_nlls(vt), "k2_late")
                    np_raw = nll_pur.score_layer_nlls(vt)
                    np_k2 = agg_layers(np_raw, "k2_late")
                    np_all = [a.mean(axis=1) for a in np_raw]
                    return fl, fc, nl_k2, np_k2, np_all

                c_fl, c_fc, c_nl, c_npk2, c_npall = _sc(cal)
                t_c = _sc(bank[target]["clean"])
                t_p = _sc(bank[target]["polluted"])

                def _fuse(a0, b0, a, b, w):
                    return fuse_clean_standardized(a0, b0, a, b, w_a=w)

                variants = {
                    "fm_role_legacy": (t_c[0], t_p[0]),
                    "fm_role_clean": (t_c[1], t_p[1]),
                    "nll_role_legacy_k2": (t_c[2], t_p[2]),
                    "nll_role_pure_k2": (t_c[3], t_p[3]),
                    "nll_role_pure_allk": (t_c[4], t_p[4]),
                    "v2m_role_legacy": (_fuse(c_fl, c_nl, t_c[0], t_c[2], 0.5), _fuse(c_fl, c_nl, t_p[0], t_p[2], 0.5)),
                    "v2m_role_pure_allk": (_fuse(c_fc, c_npall, t_c[1], t_c[4], 0.5), _fuse(c_fc, c_npall, t_p[1], t_p[4], 0.5)),
                    "v2m_role_pure_k2": (_fuse(c_fc, c_npk2, t_c[1], t_c[3], 0.5), _fuse(c_fc, c_npk2, t_p[1], t_p[3], 0.5)),
                }
                out[m][target][reg] = {}
                for vn, (sc_c, sc_p) in variants.items():
                    out[m][target][reg][vn] = eval_turn_metrics(bank[target]["test"], bank[target]["clean"], sc_c, bank[target]["polluted"], sc_p)
                print(
                    f"[{m:10s} {target:4s}/{reg:3s}] "
                    f"fm_leg={out[m][target][reg]['fm_role_legacy']['hit1']:5.2f} fm_cln={out[m][target][reg]['fm_role_clean']['hit1']:5.2f} | "
                    f"v2m_leg={out[m][target][reg]['v2m_role_legacy']['hit1']:5.2f} v2m_pur_k2={out[m][target][reg]['v2m_role_pure_k2']['hit1']:5.2f} v2m_pur_all={out[m][target][reg]['v2m_role_pure_allk']['hit1']:5.2f}",
                    flush=True,
                )

    # Print 30-cell macro averages
    print(f"\n=== 30-CELL MACRO AVERAGES (elapsed={time.time()-t0:.0f}s) ===", flush=True)
    for vn in ("fm_role_legacy", "fm_role_clean", "nll_role_legacy_k2", "nll_role_pure_k2", "nll_role_pure_allk", "v2m_role_legacy", "v2m_role_pure_k2", "v2m_role_pure_allk"):
        h1_all = np.mean([out[m][d][r][vn]["hit1"] for m in models for d in ("cp", "bfcl", "ipi") for r in ("in", "out")])
        h1_out = np.mean([out[m][d]["out"][vn]["hit1"] for m in models for d in ("cp", "bfcl", "ipi")])
        h1_cp_out = np.mean([out[m]["cp"]["out"][vn]["hit1"] for m in models])
        print(f"  {vn:22s} | 30-cell Hit@1={h1_all:5.2f}% | 15-cell LODO-OUT={h1_out:5.2f}% | 5-model CP-OUT={h1_cp_out:5.2f}%", flush=True)

    p_out = ROOT / "outputs/v6-pure/stage1_detrick_30cell.json"
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"Saved -> {p_out}", flush=True)


if __name__ == "__main__":
    main()
