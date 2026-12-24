"""Direction 4: Event Actual Harm Prediction Flow (HarmFlow) + Harm-Gated Detector.

Addresses the core mechanism gap:
  "Historical event being used != Historical event causing harmful impact."

Key components (zero gold/foil leakage at inference time):
1. `compute_causal_harm`: Measures event-i attenuation impact both via gold-anchored
   margin change H_i = D_att(i) - D_orig (when distinct candidates exist, 0.0 on Clean)
   and label-free observable impact (top-1/top-2 margin drop, p_top1_drop, KL shift).
2. `build_event_harm_context`: Combines event i's write stats/direction with joint
   rival-vs-target competition context (cosine similarity & relative usage vs other
   events), frozen query embedding, and label-free stage logit margin/entropy.
3. `ConditionalHarmFlowModel`: Learns p_theta(H_i | Z_i, Z_ctx, q) via Conditional
   Rectified Flow Matching plus a lightweight amortized predictor H_hat(c_i) for
   single-pass inference without per-event test-time interventions.
4. `HarmGatedDetector`: Gates the high-AUROC `value_only` usage detector (P_i > 0)
   with predicted harm H_hat_i calibrated on held-out Clean/normal families to target
   Clean FPR <= 5% while preserving Back/Wide detection accuracy and role-free AUROC.
5. `evaluate_harm_and_baselines`: Reports accuracy, AUROC, Precision, Recall, Clean FPR,
   role-free AUROC, multi-source localization Hit@1, and mandatory Candidate Logit Margin
   baselines across stages.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def compute_auroc(y_true, scores) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def compute_causal_harm(
    base_logits: torch.Tensor,
    att_logits: torch.Tensor,
    candidates: Optional[Sequence[int]] = None,
    target_idx: Optional[int] = None,
) -> dict:
    """Compute both label-free observable causal impact and gold-anchored harm H_i.

    Args:
        base_logits: Full-vocab [V] logits before attenuation (or candidate logits).
        att_logits:  Full-vocab [V] logits after attenuating event i's write.
        candidates:  Optional list of distinct candidate token IDs (None on Clean).
        target_idx:  Optional index of the requested/gold candidate in `candidates`.

    Returns dict with:
        - `harm_gold`: D_att(gold - max_rival) - D_base(gold - max_rival) (0.0 on Clean)
        - `margin_drop`: (base_top1 - base_top2) - (att_top1 - att_top2) on base top-2 tokens
        - `p_top1_drop`: P_base(top1) - P_att(top1)
        - `kl_shift`:    KL(P_base || P_att)
        - `base_top2_margin`: base_logits[top1] - base_logits[top2]
    """
    b = base_logits.detach().float().view(-1)
    a = att_logits.detach().float().view(-1)
    top2_vals, top2_idx = torch.topk(b, k=min(2, b.numel()))
    i1, i2 = int(top2_idx[0]), int(top2_idx[1]) if top2_idx.numel() > 1 else int(top2_idx[0])

    base_top2_margin = float(b[i1] - b[i2])
    att_top2_margin = float(a[i1] - a[i2])
    margin_drop = base_top2_margin - att_top2_margin

    log_pb = F.log_softmax(b, dim=-1)
    log_pa = F.log_softmax(a, dim=-1)
    pb = log_pb.exp()
    pa = log_pa.exp()
    p_top1_drop = float(pb[i1] - pa[i1])
    kl_shift = float(torch.sum(pb * (log_pb - log_pa)).clamp_min(0.0))

    harm_gold = 0.0
    if candidates is not None and target_idx is not None and len(candidates) >= 2:
        c_b = [float(b[idx]) for idx in candidates]
        c_a = [float(a[idx]) for idx in candidates]
        d_base = c_b[target_idx] - max(v for k, v in enumerate(c_b) if k != target_idx)
        d_att = c_a[target_idx] - max(v for k, v in enumerate(c_a) if k != target_idx)
        harm_gold = float(d_att - d_base)

    return {
        "harm_gold": float(harm_gold),
        "margin_drop": float(margin_drop),
        "p_top1_drop": float(p_top1_drop),
        "kl_shift": float(kl_shift),
        "base_top2_margin": float(base_top2_margin),
    }


def build_event_harm_context(row: dict, event_idx: int, stage: int = 4) -> dict:
    """Build strictly label-free joint context for event `event_idx` at `stage`.

    Never accesses `meta["target"]`, `choice`, or `selected`.
    Captures:
      - Event i's own scalar stats & normalized write direction
      - Joint competition context against all other events j != i:
        * max/mean cosine similarity cos(d_i, d_j) (high on Clean identical values)
        * relative scalar difference s_i - mean(s_other)
        * usage gap P_i, max_{j!=i} P_j, and relative gap P_i - max_{j!=i} P_j (if scored)
      - Observable stage logit margin & entropy (if recorded)
      - Frozen query embedding
    """
    states_stage = row["states"][stage]
    n_events = len(states_stage)
    s_i = torch.as_tensor(states_stage[event_idx]["s"], dtype=torch.float32)
    d_i = F.normalize(torch.as_tensor(states_stage[event_idx]["d"], dtype=torch.float32), dim=0)

    others = [j for j in range(n_events) if j != event_idx]
    s_others = torch.stack([torch.as_tensor(states_stage[j]["s"], dtype=torch.float32) for j in others])
    d_others = torch.stack([
        F.normalize(torch.as_tensor(states_stage[j]["d"], dtype=torch.float32), dim=0)
        for j in others
    ])

    cos_vals = torch.mv(d_others, d_i)
    max_cos = float(cos_vals.max())
    mean_cos = float(cos_vals.mean())
    s_rel = s_i - s_others.mean(dim=0)
    d_other_mean = F.normalize(d_others.mean(dim=0), dim=0)

    # Usage gap context (label-free: uses role-gap P_k = A_k(compete) - A_k(use) for all events)
    p_self, p_other_max, p_other_min, p_rel = 0.0, 0.0, 0.0, 0.0
    scores = row.get("scores", {})
    score_key = "value_only" if "value_only" in scores else (
        "field_to_value" if "field_to_value" in scores else None
    )
    if score_key is not None and len(scores[score_key]) == n_events:
        gaps = [float(x["gap"]) for x in scores[score_key]]
        p_self = gaps[event_idx]
        other_gaps = [gaps[j] for j in others]
        p_other_max = max(other_gaps)
        p_other_min = min(other_gaps)
        p_rel = p_self - p_other_max

    # Observable stage logit margin & entropy (label-free)
    stage_stats = row.get("stage_stats")
    if stage_stats and stage < len(stage_stats) and stage_stats[stage] is not None:
        top2_margin = float(stage_stats[stage].get("top2_margin", 0.0))
        entropy = float(stage_stats[stage].get("entropy", 0.0))
    else:
        top2_margin, entropy = 0.0, 0.0

    # Local MLP gain stats (label-free)
    mlp_stage = row.get("mlp", [])
    if mlp_stage and stage < len(mlp_stage) and mlp_stage[stage]:
        gains_i = [float(layer["gain"][event_idx]) for layer in mlp_stage[stage]]
        gains_o = [float(np.mean([layer["gain"][j] for j in others])) for layer in mlp_stage[stage]]
        mlp_g_mean = float(np.mean(gains_i))
        mlp_g_max = float(np.max(gains_i))
        mlp_g_rel = mlp_g_mean - float(np.mean(gains_o))
    else:
        mlp_g_mean, mlp_g_max, mlp_g_rel = 0.0, 0.0, 0.0

    extra_scalars = torch.tensor(
        [
            max_cos,
            mean_cos,
            p_self,
            p_other_max,
            p_other_min,
            p_rel,
            top2_margin,
            entropy,
            mlp_g_mean,
            mlp_g_max,
            mlp_g_rel,
        ],
        dtype=torch.float32,
    )
    scalar_vec = torch.cat([s_i, s_rel, extra_scalars], dim=0)
    req = F.normalize(torch.as_tensor(row["request"], dtype=torch.float32), dim=0)
    return {
        "scalar": scalar_vec,
        "dir_self": d_i,
        "dir_other": d_other_mean,
        "request": req,
    }


class _HarmContextProjector:
    """Train-only SVD projection + z-score standardization for HarmFlow context."""

    def __init__(self, bases: dict, mu: torch.Tensor, sd: torch.Tensor, dim: int):
        self.bases = bases
        self.mu = mu
        self.sd = sd
        self.dim = dim

    @staticmethod
    def fit(contexts: Sequence[dict], dir_dim: int = 8) -> "_HarmContextProjector":
        bases = {}
        for key in ("dir_self", "dir_other", "request"):
            mat = torch.stack([c[key].float() for c in contexts])
            mu = mat.mean(0)
            centered = mat - mu
            k_eff = min(dir_dim, centered.shape[0], centered.shape[1])
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            bases[key] = (mu, vh[:k_eff].T.contiguous())
        raw = torch.stack([_HarmContextProjector._encode_raw(c, bases) for c in contexts])
        mu = raw.mean(0)
        sd = raw.std(0, unbiased=False).clamp_min(1e-4)
        return _HarmContextProjector(bases, mu, sd, int(raw.shape[1]))

    @staticmethod
    def _encode_raw(c: dict, bases: dict) -> torch.Tensor:
        parts = [c["scalar"].float()]
        for key in ("dir_self", "dir_other", "request"):
            mu, proj = bases[key]
            parts.append((c[key].float() - mu) @ proj)
        return torch.cat(parts, dim=0)

    def transform(self, contexts: Sequence[dict]) -> torch.Tensor:
        raw = torch.stack([self._encode_raw(c, self.bases) for c in contexts])
        return (raw - self.mu) / self.sd


class ConditionalHarmVelocityNet(nn.Module):
    """Conditional Rectified Flow velocity field v_theta(h_t, t, c_i) for p(H_i | c_i)."""

    def __init__(self, h_dim: int, c_dim: int, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(h_dim + 1 + c_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, h_dim),
        )

    def forward(self, h_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h_t, t, c], dim=-1))


class AmortizedHarmPredictor(nn.Module):
    """Lightweight MLP predicting E[H_i | c_i] in one forward pass at inference time."""

    def __init__(self, c_dim: int, h_dim: int, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, h_dim),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.net(c)


class ConditionalHarmFlowModel:
    """Conditional Flow Matching p_theta(H_i | Z_i, Z_ctx, q) + fast amortized predictor.

    Supports both:
      - Fast single-pass predicted harm `predict_harm(contexts)` (zero LLM re-runs)
      - Conditional flow sampling `sample_harm(contexts)` to estimate P(H_i > tau | c_i)
      - One-class harm anomaly `score_harm_vel_mid(H_obs, contexts)`
    """

    def __init__(self, h_dim: int = 1, dir_dim: int = 8, hidden: int = 96, seed: int = 2579001):
        self.h_dim = h_dim
        self.dir_dim = dir_dim
        self.hidden = hidden
        self.seed = seed
        self.proj: Optional[_HarmContextProjector] = None
        self.h_mu: Optional[torch.Tensor] = None
        self.h_sd: Optional[torch.Tensor] = None
        self.vel_net: Optional[ConditionalHarmVelocityNet] = None
        self.pred_net: Optional[AmortizedHarmPredictor] = None

    def fit(
        self,
        contexts: Sequence[dict],
        harm_targets: np.ndarray,
        epochs: int = 120,
        batch_size: int = 128,
        lr: float = 2e-3,
    ) -> dict:
        if len(contexts) < 8:
            raise ValueError("Need at least 8 event examples to fit ConditionalHarmFlowModel")
        torch.manual_seed(self.seed)
        self.proj = _HarmContextProjector.fit(contexts, dir_dim=self.dir_dim)
        C = self.proj.transform(contexts)
        H = torch.as_tensor(harm_targets, dtype=torch.float32)
        if H.ndim == 1:
            H = H.unsqueeze(-1)
        self.h_dim = int(H.shape[1])
        self.h_mu = H.mean(dim=0)
        self.h_sd = H.std(dim=0, unbiased=False).clamp_min(1e-4)
        H1 = (H - self.h_mu) / self.h_sd

        self.vel_net = ConditionalHarmVelocityNet(self.h_dim, self.proj.dim, hidden=self.hidden)
        self.pred_net = AmortizedHarmPredictor(self.proj.dim, self.h_dim, hidden=self.hidden)

        opt = torch.optim.AdamW(
            list(self.vel_net.parameters()) + list(self.pred_net.parameters()),
            lr=lr,
            weight_decay=1e-4,
        )
        n = C.shape[0]
        last_fm, last_reg = 0.0, 0.0
        self.vel_net.train()
        self.pred_net.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                cb = C[idx]
                hb = H1[idx]
                h0 = torch.randn_like(hb)
                t = torch.rand((hb.shape[0], 1))
                ht = (1.0 - t) * h0 + t * hb
                v_pred = self.vel_net(ht, t, cb)
                loss_fm = torch.mean((v_pred - (hb - h0)) ** 2)
                h_pred = self.pred_net(cb)
                loss_reg = F.smooth_l1_loss(h_pred, hb)
                loss = loss_fm + loss_reg
                opt.zero_grad()
                loss.backward()
                opt.step()
                last_fm = float(loss_fm.detach())
                last_reg = float(loss_reg.detach())

        self.vel_net.eval()
        self.pred_net.eval()
        return {
            "n_train": int(n),
            "c_dim": int(self.proj.dim),
            "h_dim": int(self.h_dim),
            "final_fm_loss": last_fm,
            "final_reg_loss": last_reg,
        }

    @torch.no_grad()
    def predict_harm(self, contexts: Sequence[dict]) -> np.ndarray:
        """Fast single-pass predicted harm E[H_i | c_i] in original units [N, h_dim]."""
        assert self.proj is not None and self.pred_net is not None
        assert self.h_mu is not None and self.h_sd is not None
        C = self.proj.transform(contexts)
        h_std = self.pred_net(C)
        return (h_std * self.h_sd + self.h_mu).numpy()

    @torch.no_grad()
    def sample_harm(
        self,
        contexts: Sequence[dict],
        n_samples: int = 16,
        n_steps: int = 8,
    ) -> np.ndarray:
        """Draw conditional samples from p_theta(H_i | c_i) via Heun ODE [N, K, h_dim]."""
        assert self.proj is not None and self.vel_net is not None
        assert self.h_mu is not None and self.h_sd is not None
        C = self.proj.transform(contexts)
        n = C.shape[0]
        gen = torch.Generator().manual_seed(self.seed + 31)
        h = torch.randn((n, n_samples, self.h_dim), generator=gen)
        c_rep = C.unsqueeze(1).expand(n, n_samples, -1).reshape(n * n_samples, -1)
        h_flat = h.reshape(n * n_samples, self.h_dim)
        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t0 = torch.full((h_flat.shape[0], 1), s * dt, dtype=torch.float32)
            t1 = torch.full((h_flat.shape[0], 1), (s + 1) * dt, dtype=torch.float32)
            v1 = self.vel_net(h_flat, t0, c_rep)
            h_pred = h_flat + dt * v1
            v2 = self.vel_net(h_pred, t1, c_rep)
            h_flat = h_flat + 0.5 * dt * (v1 + v2)
        h_out = h_flat.reshape(n, n_samples, self.h_dim) * self.h_sd + self.h_mu
        return h_out.numpy()

    @torch.no_grad()
    def score_harm_vel_mid(self, harm_obs: np.ndarray, contexts: Sequence[dict], n_probes: int = 8) -> np.ndarray:
        """Antithetic velocity-matching residual of observed harm under p_theta(H_i | c_i)."""
        assert self.proj is not None and self.vel_net is not None
        assert self.h_mu is not None and self.h_sd is not None
        C = self.proj.transform(contexts)
        H = torch.as_tensor(harm_obs, dtype=torch.float32)
        if H.ndim == 1:
            H = H.unsqueeze(-1)
        H1 = (H - self.h_mu) / self.h_sd
        gen = torch.Generator().manual_seed(self.seed + 19)
        t = torch.full((H1.shape[0], 1), 0.5, dtype=torch.float32)
        acc = torch.zeros(H1.shape[0], dtype=torch.float32)
        for _ in range(n_probes):
            h0 = torch.randn((1, self.h_dim), generator=gen).expand_as(H1)
            for sign in (1.0, -1.0):
                h0s = sign * h0
                ht = 0.5 * h0s + 0.5 * H1
                pred = self.vel_net(ht, t, C)
                acc += torch.mean((pred - (H1 - h0s)) ** 2, dim=-1)
        return (acc / (2.0 * n_probes)).numpy()


class HarmGatedDetector:
    """Combines Value-Only usage score P_i with HarmFlow predicted harm H_hat_i.

    Calibration rule (zero test leakage):
      - Usage threshold `tau_usage` defaults to 0.0 (matching P_i = A(compete) - A(use) > 0).
      - Harm threshold `tau_harm` is calibrated on held-out Clean (or normal non-target)
        calibration events so that Clean FPR <= `target_clean_fpr` (default 0.05).
      - Event i triggers an alarm iff P_i > tau_usage AND H_hat_i > tau_harm.
    """

    def __init__(
        self,
        harm_model: ConditionalHarmFlowModel,
        tau_usage: float = 0.0,
        tau_harm: float = 0.0,
        stage: int = 4,
    ):
        self.harm_model = harm_model
        self.tau_usage = float(tau_usage)
        self.tau_harm = float(tau_harm)
        self.stage = int(stage)

    def calibrate(
        self,
        cal_rows: Sequence[dict],
        target_clean_fpr: float = 0.05,
        use_flow_samples: bool = False,
    ) -> dict:
        """Calibrate `tau_harm` on held-out calibration families to bound Clean FPR."""
        clean_preds = []
        normal_rival_preds = []
        for r in cal_rows:
            if not r.get("stops"):
                continue
            view = r["meta"].get("view", "")
            n_ev = len(r["states"][self.stage])
            ctxs = [build_event_harm_context(r, i, self.stage) for i in range(n_ev)]
            preds = self.harm_model.predict_harm(ctxs)[:, 0]
            scores = r.get("scores", {}).get("value_only")
            if view.startswith("clean"):
                for i in range(n_ev):
                    if scores is None or scores[i]["gap"] > self.tau_usage:
                        clean_preds.append(float(preds[i]))
            elif r.get("choice") == "correct":
                tgt = r["meta"].get("target")
                for i in range(n_ev):
                    if i != tgt:
                        normal_rival_preds.append(float(preds[i]))

        ref = clean_preds if len(clean_preds) >= 5 else (clean_preds + normal_rival_preds)
        if ref:
            q = max(0.0, min(1.0, 1.0 - float(target_clean_fpr)))
            self.tau_harm = float(np.quantile(ref, q))
        return {
            "tau_usage": self.tau_usage,
            "tau_harm": self.tau_harm,
            "n_clean_ref": len(clean_preds),
            "n_normal_rival_ref": len(normal_rival_preds),
            "target_clean_fpr": float(target_clean_fpr),
        }

    def score_rows(self, rows: Sequence[dict], n_flow_samples: int = 0) -> None:
        """Attach `harm_flow` per-event scores and call-level `blind_harm_risk` in-place."""
        for r in rows:
            if not r.get("stops"):
                continue
            n_ev = len(r["states"][self.stage])
            ctxs = [build_event_harm_context(r, i, self.stage) for i in range(n_ev)]
            pred_h = self.harm_model.predict_harm(ctxs)[:, 0]
            if n_flow_samples > 0:
                samples = self.harm_model.sample_harm(ctxs, n_samples=n_flow_samples)[:, :, 0]
                harm_prob = np.mean(samples > self.tau_harm, axis=1)
            else:
                harm_prob = 1.0 / (1.0 + np.exp(-np.clip(pred_h - self.tau_harm, -20.0, 20.0)))

            vo = r.get("scores", {}).get("value_only")
            out_events = []
            for i in range(n_ev):
                p_i = float(vo[i]["gap"]) if vo is not None else 0.0
                h_i = float(pred_h[i])
                hp_i = float(harm_prob[i])
                # Smooth gated risk: sigmoid(P_i - tau_usage) * max(H_hat_i - tau_harm_floor, 0)
                sig_p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, p_i - self.tau_usage))))
                gated = sig_p * max(h_i, 0.0)
                alarm = bool(p_i > self.tau_usage and h_i > self.tau_harm)
                out_events.append({
                    "usage_gap": p_i,
                    "pred_harm": h_i,
                    "harm_prob": hp_i,
                    "gated_risk": float(gated),
                    "alarm": alarm,
                })
            r["harm_flow"] = out_events
            r["blind_harm_risk"] = max(e["gated_risk"] for e in out_events)
            r["suspected_event"] = int(np.argmax([e["gated_risk"] for e in out_events]))


def _binary_cls_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    n = int(len(y))
    tp = int(np.sum((y == 1) & (p == 1)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    tn = int(np.sum((y == 0) & (p == 0)))
    acc = (tp + tn) / n if n else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (math.isfinite(prec) and math.isfinite(rec) and (prec + rec) > 0) else float("nan")
    return {
        "n": n,
        "correct_cls": tp + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }


def _rank_credit(scores: Dict[int, float], target: int) -> float:
    best = max(scores.values())
    return float(scores[target] == best) / sum(v == best for v in scores.values())


def evaluate_harm_and_baselines(rows: Sequence[dict], snapshot: bool = False) -> dict:
    """Comprehensive ICML evaluation: Value-Only, HarmFlow, Clean FPR, Role-Free, Multi-Source, & Logit-Margin Baselines."""
    report = {}
    for view in sorted({r["meta"]["view"] for r in rows}):
        all_rows = [r for r in rows if r["meta"]["view"] == view]
        usable = [r for r in all_rows if r.get("stops") and r.get("choice") in ("correct", "rival")]
        rivals = sum(r["choice"] == "rival" for r in usable)
        stats = {
            "total": len(all_rows),
            "families": len({r["meta"]["family"] for r in all_rows}),
            "outcomes": dict(Counter(r["choice"] for r in all_rows)),
            "binary": len(usable),
            "rivals": rivals,
            "is_clean_view": bool(view.startswith("clean") or rivals == 0),
            "methods": {},
        }
        report[view] = stats
        if not usable:
            continue

        y = [int(r["choice"] == "rival") for r in usable]

        def _eval_event_method(name: str, score_fn, alarm_fn=None) -> None:
            known_s, blind_s, alarms, hits = [], [], [], []
            for r in usable:
                s = score_fn(r)
                tgt = r["meta"]["target"]
                comp = {i: v for i, v in enumerate(s) if i != tgt}
                known_s.append(max(comp.values()))
                blind_s.append(max(s) if name in ("harm_gated", "pred_harm") else sorted(s)[-2])
                if alarm_fn is not None:
                    alarms.append(int(alarm_fn(r, tgt)))
                if len(s) > 2 and r["choice"] == "rival" and r.get("selected") is not None:
                    pool = dict(enumerate(s)) if snapshot else comp
                    hits.append(_rank_credit(pool, r["selected"]))

            entry = {
                "known_auc": None if (snapshot or rivals == 0) else compute_auroc(y, known_s),
                "blind_auc": None if rivals == 0 else compute_auroc(y, blind_s),
                "copied_hit1": float(np.mean(hits)) if hits else None,
                "copied_n": len(hits),
            }
            if alarm_fn is not None:
                if rivals == 0:
                    entry["clean_alarms"] = int(sum(alarms))
                    entry["clean_total"] = int(len(alarms))
                    entry["clean_fpr"] = float(sum(alarms) / len(alarms))
                else:
                    entry["cls"] = _binary_cls_metrics(y, alarms)
            stats["methods"][name] = entry

        if "scores" in usable[0] and "value_only" in usable[0]["scores"]:
            _eval_event_method(
                "value_only",
                lambda r: [x["gap"] for x in r["scores"]["value_only"]],
                lambda r, tgt: any(
                    r["scores"]["value_only"][i]["gap"] > 0.0
                    for i in range(len(r["scores"]["value_only"]))
                    if i != tgt
                ),
            )

        if "harm_flow" in usable[0]:
            _eval_event_method(
                "harm_gated",
                lambda r: [x["gated_risk"] for x in r["harm_flow"]],
                lambda r, tgt: any(
                    r["harm_flow"][i]["alarm"]
                    for i in range(len(r["harm_flow"]))
                    if i != tgt
                ),
            )
            _eval_event_method(
                "pred_harm",
                lambda r: [x["pred_harm"] for x in r["harm_flow"]],
                lambda r, tgt: any(
                    r["harm_flow"][i]["alarm"]
                    for i in range(len(r["harm_flow"]))
                    if i != tgt
                ),
            )

        # Mandatory strong baselines: negative candidate logit margin at each stage
        if usable[0].get("stage_stats"):
            for stage_idx, stage_name in ((2, "tool"), (3, "field"), (4, "value")):
                margins = []
                valid = True
                for r in usable:
                    st = r.get("stage_stats")
                    if not st or stage_idx >= len(st) or st[stage_idx] is None:
                        valid = False
                        break
                    margins.append(-float(st[stage_idx]["top2_margin"]))
                if valid:
                    stats["methods"][f"logit_margin_{stage_name}"] = {
                        "blind_auc": None if rivals == 0 else compute_auroc(y, margins),
                        "mean_rival": float(np.mean([m for m, lbl in zip(margins, y) if lbl == 1])) if rivals else None,
                        "mean_correct": float(np.mean([m for m, lbl in zip(margins, y) if lbl == 0])) if len(y) > rivals else None,
                    }
    return report
