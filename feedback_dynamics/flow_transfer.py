"""Study 3: Flow Matching method transfer validation on Attention-MLP feedback dynamics.

Transfers our zero-pollution-label Rectified Flow + Numerically integrated CNF Log-Density machinery
(`FeedbackFlow`) directly onto the late-layer Attention-MLP feedback loop:
- Transfer A (Cross-Layout One-Class Anomaly Detection):
  Train strictly on healthy (`both_correct` on `wide`) observable feedback features
  x_l in R^10 (zero gold/foil leakage). Evaluate zero-shot transfer to `back`
  (separating runaway hijacked `both_late`/`both_early` trajectories from healthy
  `both_correct`), benchmarked against matched-feature Mahalanobis, Autoencoder,
  and scalar MLP/Attn ratio rule.
- Transfer B (Cross-Regime Causal Sensitivity):
  Evaluate whether the SAME healthy FeedbackFlow model assigns higher anomaly
  scores to artificially induced runaway states (`push_same`, `push_same_lockA`)
  and lower scores to stabilized states (`push_same_lockM`, `zero_D`).
- Transfer C (Closed-Loop Flow-Gated MLP Damping):
  Two-pass replay: when FeedbackFlow anomaly score at the
  early-far band exceeds threshold tau (calibrated at healthy p90), dampen late
  MLP output by `gamma` (`flow_gated_mlp_damp`), compared against `always_mlp_damp`
  and `random_gated_mlp_damp` on both `back` (rescue) and `wide` (harm/retention).
"""

from __future__ import annotations

from contextlib import ExitStack
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from histoflow_role.flow_model import exact_divergence
from pollution_intervene import hook
from recovery.intervene import eligible, locations, observe
from retention.observe import complete, score


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Exact Mann-Whitney U with tie handling
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or n_pos == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    ends = np.r_[np.flatnonzero(np.diff(s[order])), len(s)-1]
    return float(np.dot(prec[ends], np.diff(np.r_[0, tp[ends]])) / n_pos)


def _tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.10) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    neg = s[y == 0]
    pos = s[y == 1]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.sort(neg)[::-1][int(target_fpr * len(neg))]
    return float(np.mean(pos > thr))


class FeedbackVelocityNet(nn.Module):
    """Layer-conditioned Rectified Flow velocity field v_theta(z_t, t, layer_pos)."""

    def __init__(self, z_dim: int, hidden: int = 96):
        super().__init__()
        self.z_dim = z_dim
        self.net = nn.Sequential(
            nn.Linear(z_dim + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, layer_pos: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, t, layer_pos], dim=-1))


class FeedbackFlowModel:
    """One-class Rectified Flow + Numerically integrated CNF Log-Density on late-layer feedback trajectories."""

    def __init__(self, z_dim: int, hidden: int = 96, seed: int = 2051201):
        self.z_dim = z_dim
        self.hidden = hidden
        self.seed = seed
        self.mu: Optional[torch.Tensor] = None
        self.sd: Optional[torch.Tensor] = None
        self.net: Optional[FeedbackVelocityNet] = None

    def fit(
        self,
        X_train: np.ndarray,
        layer_pos_train: np.ndarray,
        epochs: int = 120,
        batch_size: int = 128,
        lr: float = 2e-3,
    ) -> dict:
        torch.manual_seed(self.seed)
        x = torch.as_tensor(X_train, dtype=torch.float32)
        lp = torch.as_tensor(layer_pos_train, dtype=torch.float32).view(-1, 1)
        self.mu = x.mean(dim=0)
        self.sd = x.std(dim=0, unbiased=False).clamp_min(1e-4)
        z1 = (x - self.mu) / self.sd

        self.net = FeedbackVelocityNet(self.z_dim, hidden=self.hidden)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        n = z1.shape[0]
        last_loss = 0.0

        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                zb = z1[idx]
                lpb = lp[idx]
                z0 = torch.randn_like(zb)
                t = torch.rand((zb.shape[0], 1))
                zt = (1.0 - t) * z0 + t * zb
                target = zb - z0
                pred = self.net(zt, t, lpb)
                loss = torch.mean((pred - target) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
                last_loss = float(loss.detach())

        self.net.eval()
        return {"n_train": int(n), "z_dim": int(self.z_dim), "final_fm_loss": last_loss}

    def _standardize(self, X: np.ndarray) -> torch.Tensor:
        assert self.mu is not None and self.sd is not None
        return (torch.as_tensor(X, dtype=torch.float32) - self.mu) / self.sd

    @torch.no_grad()
    def score_vel_mid(self, X: np.ndarray, layer_pos: np.ndarray, n_probes: int = 8) -> np.ndarray:
        """Antithetic velocity-matching residual at t=0.5 (fast, deterministic)."""
        assert self.net is not None
        z1 = self._standardize(X)
        lp = torch.as_tensor(layer_pos, dtype=torch.float32).view(-1, 1)
        gen = torch.Generator().manual_seed(self.seed + 17)
        t = torch.full((z1.shape[0], 1), 0.5, dtype=torch.float32)
        acc = torch.zeros(z1.shape[0], dtype=torch.float32)
        for _ in range(n_probes):
            z0 = torch.randn((1, self.z_dim), generator=gen).expand_as(z1)
            for sign in (1.0, -1.0):
                z0s = sign * z0
                zt = 0.5 * z0s + 0.5 * z1
                pred = self.net(zt, t, lp)
                acc += torch.mean((pred - (z1 - z0s)) ** 2, dim=-1)
        return (acc / (2.0 * n_probes)).numpy()

    def score_cnf_nll(self, X: np.ndarray, layer_pos: np.ndarray, n_steps: int = 12) -> np.ndarray:
        """Midpoint reverse-ODE CNF negative log-density -log p(z1 | layer_pos)."""
        assert self.net is not None
        z = self._standardize(X)
        lp = torch.as_tensor(layer_pos, dtype=torch.float32).view(-1, 1)
        dt = -1.0 / n_steps
        log_det = torch.zeros(z.shape[0], dtype=torch.float32)

        for step in range(n_steps):
            t_cur = 1.0 + step * dt
            t_mid = t_cur + 0.5 * dt
            t_cur_t = torch.full((z.shape[0], 1), t_cur, dtype=torch.float32)
            t_mid_t = torch.full((z.shape[0], 1), t_mid, dtype=torch.float32)

            def v_cur(z_in):
                return self.net(z_in, t_cur_t, lp)

            with torch.no_grad():
                k1 = self.net(z, t_cur_t, lp)
                z_mid = z + 0.5 * dt * k1

            def v_mid(z_in):
                return self.net(z_in, t_mid_t, lp)

            div_mid = exact_divergence(v_mid, z_mid)
            with torch.no_grad():
                k2 = self.net(z_mid, t_mid_t, lp)
                z = z + dt * k2
                # Reverse ODE from t=1 to t=0: log p1(z1) = log p0(z0) - int_0^1 div(v) dt
                # Since dt < 0, log_det accumulates -div * (-dt) = +div * dt -> wait:
                # d(log p)/dt = -div(v), so log p(1) - log p(0) = -int_0^1 div(v) dt.
                # Summing div_mid * (-dt) = +int_0^1 div(v) dt, so -log p(1) = -log p0(z0) + int_0^1 div(v) dt.
                log_det = log_det + div_mid * (-dt)

        log_p0 = -0.5 * (
            torch.sum(z ** 2, dim=-1) + self.z_dim * math.log(2.0 * math.pi)
        )
        nll = -log_p0 + log_det
        return nll.detach().numpy()


class MahalanobisBaseline:
    """Matched-feature regularized Mahalanobis one-class baseline."""

    def __init__(self, reg: float = 1e-3):
        self.reg = reg
        self.mu: Optional[np.ndarray] = None
        self.inv_cov: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> None:
        self.mu = X.mean(axis=0)
        xc = X - self.mu
        cov = (xc.T @ xc) / max(len(X) - 1, 1) + self.reg * np.eye(X.shape[1])
        self.inv_cov = np.linalg.inv(cov)

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.inv_cov is not None
        xc = X - self.mu
        return np.einsum("ij,jk,ik->i", xc, self.inv_cov, xc)


class AutoencoderBaseline:
    """Matched-feature MLP Autoencoder one-class baseline."""

    def __init__(self, z_dim: int, bottleneck: int = 4, seed: int = 2051202):
        self.z_dim = z_dim
        self.bottleneck = bottleneck
        self.seed = seed
        self.mu: Optional[torch.Tensor] = None
        self.sd: Optional[torch.Tensor] = None
        self.net: Optional[nn.Module] = None

    def fit(self, X: np.ndarray, epochs: int = 100, lr: float = 3e-3) -> None:
        torch.manual_seed(self.seed)
        x = torch.as_tensor(X, dtype=torch.float32)
        self.mu = x.mean(dim=0)
        self.sd = x.std(dim=0, unbiased=False).clamp_min(1e-4)
        z = (x - self.mu) / self.sd
        self.net = nn.Sequential(
            nn.Linear(self.z_dim, 32),
            nn.SiLU(),
            nn.Linear(32, self.bottleneck),
            nn.SiLU(),
            nn.Linear(self.bottleneck, 32),
            nn.SiLU(),
            nn.Linear(32, self.z_dim),
        )
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.net.train()
        for _ in range(epochs):
            loss = torch.mean((self.net(z) - z) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.net.eval()

    @torch.no_grad()
    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.net is not None and self.mu is not None and self.sd is not None
        z = (torch.as_tensor(X, dtype=torch.float32) - self.mu) / self.sd
        return torch.mean((self.net(z) - z) ** 2, dim=-1).numpy()


def _extract_far_samples(
    records: Sequence[dict],
    layout: str,
    outcomes: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Collect per-request far-layer feature matrices [N_req, L_far, D] and metadata."""
    feats, lpos, meta = [], [], []
    for rec in records:
        if not rec.get("eligible") or rec.get("layout") != layout or "traces" not in rec:
            continue
        if outcomes is not None and rec.get("outcome") not in outcomes:
            continue
        far = rec["far_layers"]
        n_far = len(far)
        for tr in rec["traces"]:
            arr = np.asarray([tr["obs_features"][j] for j in far], dtype=np.float32)
            pos = np.linspace(0.0, 1.0, n_far, dtype=np.float32)
            feats.append(arr)
            lpos.append(pos)
            meta.append({"outcome": rec["outcome"], "choice": tr["choice"], "side": tr["side"]})
    if not feats:
        return np.zeros((0, 1, 10), dtype=np.float32), np.zeros((0, 1), dtype=np.float32), []
    return np.stack(feats, axis=0), np.stack(lpos, axis=0), meta


def run_transfer_a_cross_layout(trajectory_records: Sequence[dict], seed: int = 2051201) -> Tuple[dict, Optional[FeedbackFlowModel]]:
    """Transfer A: Train strictly on healthy `wide` (both_correct), test zero-shot on `back`."""
    families = sorted({r["meta"]["family"] for r in trajectory_records})
    mid = len(families)//2
    train_ids = families[:max(1, mid*3//4)]
    cal_ids = families[len(train_ids):mid]
    def subset(ids):
        return [r for r in trajectory_records if r["meta"]["family"] in ids]
    X_cal, P_cal, _ = _extract_far_samples(subset(cal_ids), "wide", ("both_correct",))
    X_tr_seq, P_tr_seq, _ = _extract_far_samples(subset(train_ids), "wide", outcomes=("both_correct",))
    X_te_seq, P_te_seq, meta_te = _extract_far_samples(subset(families[mid:]), "back")

    if len(X_tr_seq) < 4 or len(X_te_seq) < 4:
        return {"status": "insufficient_samples", "n_train_req": int(len(X_tr_seq)), "n_test_req": int(len(X_te_seq))}, None

    n_tr, n_far, d_feat = X_tr_seq.shape
    X_tr_flat = X_tr_seq.reshape(-1, d_feat)
    P_tr_flat = P_tr_seq.reshape(-1)

    flow = FeedbackFlowModel(z_dim=d_feat, hidden=96, seed=seed)
    train_info = flow.fit(X_tr_flat, P_tr_flat)

    maha = MahalanobisBaseline()
    maha.fit(X_tr_flat)

    ae = AutoencoderBaseline(z_dim=d_feat, bottleneck=4, seed=seed + 1)
    ae.fit(X_tr_flat)

    # Evaluate on Back: positive (anomaly=1) = hijacked (both_late / both_early / choice==foil)
    # Exclude swapped and unclassified pairs from the common-source comparison.
    n_te = X_te_seq.shape[0]
    X_te_flat = X_te_seq.reshape(-1, d_feat)
    P_te_flat = P_te_seq.reshape(-1)

    s_vel = flow.score_vel_mid(X_te_flat, P_te_flat).reshape(n_te, n_far).mean(axis=1)
    s_cnf = flow.score_cnf_nll(X_te_flat, P_te_flat).reshape(n_te, n_far).mean(axis=1)
    s_maha = maha.score(X_te_flat).reshape(n_te, n_far).mean(axis=1)
    s_ae = ae.score(X_te_flat).reshape(n_te, n_far).mean(axis=1)
    # Simple rule baseline: mean mlp_to_attn_norm (index 8) * opp_sign_ratio (index 3)
    s_rule = (X_te_seq[:, :, 8] * np.clip(X_te_seq[:, :, 3], 0.0, None)).mean(axis=1)

    # Calibrate healthy p90 threshold on train (wide both_correct)
    tau_p90 = None
    if len(X_cal) and n_far >= 2:
        k = n_far//2
        sc = flow.score_vel_mid(X_cal[:,:k].reshape(-1,d_feat), P_cal[:,:k].reshape(-1))
        tau_p90 = float(np.quantile(sc.reshape(-1,k).mean(1), .90))
    keep = np.array([m["outcome"] in ("both_correct","both_late","both_early")
                     for m in meta_te[::2]])
    y_pair_hijack = np.array([m["outcome"] != "both_correct" for m in meta_te[::2]], int)[keep]
    y_req_error = np.asarray([1 if m["choice"] != "correct" else 0 for m in meta_te], dtype=np.int64)

    def _pack_metrics(y: np.ndarray, paired=False) -> dict:
        out = {}
        for name, sc in (
            ("feedback_flow_vel_mid", s_vel),
            ("feedback_flow_cnf_nll", s_cnf),
            ("mahalanobis", s_maha),
            ("autoencoder", s_ae),
            ("mlp_attn_ratio_rule", s_rule),
        ):
            if paired:
                sc = sc.reshape(-1,2).mean(1)[keep]
            out[name] = {
                "auroc": _auroc(y, sc),
                "auprc": _auprc(y, sc),
                "tpr_at_10fpr": _tpr_at_fpr(y, sc, 0.10),
                "mean_pos": float(np.mean(sc[y == 1])) if np.any(y == 1) else float("nan"),
                "mean_neg": float(np.mean(sc[y == 0])) if np.any(y == 0) else float("nan"),
            }
        return out

    result = {
        "status": "ok",
        "train_info": train_info,
        "train_ids": train_ids, "calibration_ids": cal_ids, "test_ids": families[mid:],
        "n_cal_req": len(X_cal), "n_test_pairs_scored": int(keep.sum()),
        "n_train_req": int(n_tr),
        "n_test_req": int(n_te),
        "n_test_hijack": int(np.sum(y_pair_hijack == 1)),
        "n_test_req_error": int(np.sum(y_req_error == 1)),
        "healthy_tau_p90": tau_p90,
        "pair_hijack_metrics": _pack_metrics(y_pair_hijack, True),
        "request_error_metrics": _pack_metrics(y_req_error),
    }
    return result, flow


def run_transfer_b_causal_sensitivity(
    hypothesis_records: Sequence[dict],
    flow: Optional[FeedbackFlowModel],
) -> dict:
    """Rescore each intervention using the same fitted model and layer grid."""
    arm_names = ("base", "push_same", "push_same_lockA", "push_same_lockM", "zero_D", "push_cross")
    buckets: Dict[str, List[float]] = {k: [] for k in arm_names}
    scores = {k: [] for k in arm_names}
    ratios: Dict[str, List[float]] = {k: [] for k in arm_names}

    for rec in hypothesis_records:
        if not rec.get("eligible") or "hypotheses" not in rec:
            continue
        for side_rec in rec["hypotheses"]:
            arms = side_rec["arms"]
            for k in arm_names:
                if k not in arms:
                    continue
                a = arms[k]
                if flow is not None:
                    feat = np.array(a["obs_features"], np.float32)
                    pos = np.linspace(0,1,len(feat),dtype=np.float32)
                    scores[k].append(float(flow.score_vel_mid(feat,pos).mean()))
                # Observable imbalance energy: |dD_far_m| - |dD_far_a| when opposing
                opp = 1.0 if (a["dD_far_a"] * a["dD_far_m"] < 0) else 0.0
                imbalance = opp * (abs(a["dD_far_m"]) - abs(a["dD_far_a"]))
                buckets[k].append(float(imbalance))
                ratios[k].append(float(a["m_norm"] / max(a["a_norm"], 1e-6)))

    summary = {}
    for k in arm_names:
        summary[k] = {
            "n": len(buckets[k]),
            "flow_mean": float(np.mean(scores[k])) if scores[k] else None,
            "paired_flow_delta": float(np.mean(np.subtract(scores[k], scores["base"]))) if scores[k] else None,
            "mean_imbalance_energy": float(np.mean(buckets[k])) if buckets[k] else float("nan"),
            "mean_mlp_to_attn_norm": float(np.mean(ratios[k])) if ratios[k] else float("nan"),
        }
    return {"status": "ok", "flow_scored": flow is not None, "arms": summary}


def run_transfer_c_flow_gated_steering(
    ctx,
    prepared_list: Sequence,
    p: int,
    flow: Optional[FeedbackFlowModel],
    tau: Optional[float],
    mlp_damp_gamma: float = 0.25,
    max_pairs_per_layout: int = 32,
) -> dict:
    """Transfer C: Two-pass Flow-Gated MLP Damping on `back` and `wide`.

    At the digit prediction step:
    1. Run the untreated forward and use the first half of far layers for the
       FeedbackFlow `vel_mid` anomaly score.
    2. If `score > tau`, dampen the remaining late `far` MLP outputs by `(1 - mlp_damp_gamma)`.
    3. Compare 4 arms on identical pairs:
       - `base`: untreated
       - `flow_gated`: dampen late MLP only when Flow anomaly score > tau
       - `always_damp`: dampen late MLP unconditionally on every request
       - `rand_gated`: dampen late MLP randomly at the exact same trigger rate as `flow_gated`
    """
    from controlprobe.design import CELLS

    if ctx is None or flow is None:
        return {"status": "skipped_no_model_or_flow"}

    if tau is None:
        return {"status": "insufficient_calibration_or_layers"}
    from .trajectory import trace_sublayers
    out = {}

    for layout in ("back", "wide"):
        n_pairs = 0
        counts = {"base": 0, "flow_gated": 0, "always_damp": 0, "rand_gated": 0}
        harm = {"flow_gated": 0, "always_damp": 0, "rand_gated": 0}
        rescue = {"flow_gated": 0, "always_damp": 0, "rand_gated": 0}
        trigger_flags: List[int] = []
        pair_cache = []
        cases = []

        for cell in CELLS:
            for prepared in prepared_list:
                cut, data = prepared[0], prepared[1]
                if n_pairs >= max_pairs_per_layout:
                    break
                ab = data[(layout, *cell)]
                ctx.start(ab[0][1], cut)
                pair = observe(ctx, ab, p)
                if not eligible(pair):
                    continue
                n_pairs += 1
                far = locations(pair[0])["far"]
                split = max(1, len(far) // 2)
                mon_layers = far[:split]
                act_layers = far[split:] if len(far) > split else far[-1:]

                def _eval_obs(obs, damp_layers: Sequence[int]) -> str:
                    obs.position()
                    with ExitStack() as stack:
                        for j in damp_layers:
                            def damp_m(mod, args, out):
                                return (out.float() * (1.0 - mlp_damp_gamma)).to(out.dtype)

                            stack.enter_context(hook(ctx.blocks[j].mlp, damp_m))
                        y = obs.step(output_attentions=False).logits[0, -1]
                    r = score(ctx, y, obs.pair)
                    res = complete(ctx, obs.task, obs.pre, y)
                    return res["choice"]

                # Compute first-pass Flow score on monitor band (label-free)
                obs_triggers = []
                for side, obs in enumerate(pair):
                    tr = trace_sublayers(obs, side)
                    feats = [tr["obs_features"][j] for j in mon_layers]
                    lpos = np.linspace(0,1,len(far),dtype=np.float32)[:split]
                    sc = float(np.mean(flow.score_vel_mid(np.asarray(feats, dtype=np.float32), lpos)))
                    trig = int(sc > tau)
                    obs_triggers.append(trig)
                    trigger_flags.append(trig)

                base_c = [pair[0].r["choice"], pair[1].r["choice"]]
                fg_c = [_eval_obs(pair[k], act_layers if obs_triggers[k] else ()) for k in (0, 1)]
                ad_c = [_eval_obs(pair[k], act_layers) for k in (0, 1)]
                pair_cache.append((base_c, fg_c, ad_c, obs_triggers))
                cases.append(dict(family=ab[0][0]["family"], cell=cell, triggers=obs_triggers,
                                  base=base_c, gated=fg_c, always=ad_c))

        # Matched-rate random gate control (deterministic)
        rng = np.random.default_rng(2051299)
        trig_rate = float(np.mean(trigger_flags)) if trigger_flags else 0.0
        flags = iter(rng.permutation(trigger_flags))
        for case, (base_c, fg_c, ad_c, _) in zip(cases, pair_cache):
            b_ok = int(base_c == ["correct", "correct"])
            f_ok = int(fg_c == ["correct", "correct"])
            a_ok = int(ad_c == ["correct", "correct"])
            r_c = [ad_c[k] if next(flags) else base_c[k] for k in (0, 1)]
            case["random"] = r_c
            r_ok = int(r_c == ["correct", "correct"])

            counts["base"] += b_ok
            counts["flow_gated"] += f_ok
            counts["always_damp"] += a_ok
            counts["rand_gated"] += r_ok
            for name, ok in (("flow_gated", f_ok), ("always_damp", a_ok), ("rand_gated", r_ok)):
                if b_ok == 1 and ok == 0:
                    harm[name] += 1
                if b_ok == 0 and ok == 1:
                    rescue[name] += 1

        out[layout] = {
            "cases": cases, "n_pairs": n_pairs,
            "trigger_rate": trig_rate, "n_triggers_per_gate": sum(trigger_flags),
            "mlp_damp_gamma": mlp_damp_gamma,
            "both_correct": counts,
            "rescue": rescue,
            "harm": harm,
        }
    return {"status": "ok", "tau": tau, "layouts": out}
