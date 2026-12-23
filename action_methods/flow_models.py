"""Trained Flow Matching methods: M1 (Antagonistic Flow), M2 (Flow-Gated Suffix RoPE),
and M3b (Counterfactual Bridge Flow with RoPE Layout-Invariance Augmentation).
"""

from contextlib import ExitStack
import math
import torch
from torch import nn

from action_control.intervene import finish, position, prompt, rotated
from action_control.learn import basis
from action_control.phase import select as phase_select
from binding_screen import prefix
from pollution_intervene import hook

from .common import (
    antagonism_stats,
    capture_decision_trace,
    inject_final_residual,
    js_divergence,
    late_layers,
    probe_neutral_prior,
    suffix_layers,
)


def _mlp_vf(in_dim: int, out_dim: int, width: int = 128) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, out_dim),
    )


# ---------------------------------------------------------------------------
# M1: Attn-vs-MLP Antagonistic Residual Flow (One-Class FM, No RoPE)
# ---------------------------------------------------------------------------

class AntagonisticResidualFlow:
    """One-Class Conditional FM modeling normal late-layer MLP writes given Attn writes."""

    def __init__(self, state: dict):
        self.s = state
        self.net = _mlp_vf(
            state["a_proj"].shape[1] + state["m_proj"].shape[1] + 2,
            state["m_proj"].shape[1],
        )
        self.net.load_state_dict(state["net"])
        self.net.eval()

    @staticmethod
    def fit(samples: list, seed: int = 2578201, epochs: int = 32, dim: int = 48):
        """Fit on clean / unbiased (attn_vec, mlp_vec, layer_norm) tuples."""
        if len(samples) < 8:
            return None, dict(status="insufficient_supervision", count=len(samples))
        torch.manual_seed(seed)
        a_mat = torch.stack([r["attn"] for r in samples]).float()
        m_mat = torch.stack([r["mlp"] for r in samples]).float()
        l_vec = torch.tensor([r["layer_norm"] for r in samples], dtype=torch.float32).unsqueeze(1)

        a_mu, m_mu = a_mat.mean(0), m_mat.mean(0)
        a_proj = basis(a_mat - a_mu, min(dim, a_mat.shape[1]))
        m_proj = basis(m_mat - m_mu, min(dim, m_mat.shape[1]))

        za = (a_mat - a_mu) @ a_proj
        zm = (m_mat - m_mu) @ m_proj
        a_sd = za.std(0, unbiased=False).clamp_min(1e-4)
        m_sd = zm.std(0, unbiased=False).clamp_min(1e-4)
        za = za / a_sd
        zm = zm / m_sd

        net = _mlp_vf(za.shape[1] + zm.shape[1] + 2, zm.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
        gen = torch.Generator().manual_seed(seed + 1)

        n = len(samples)
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for idx in perm.split(64):
                z1 = zm[idx]
                z0 = torch.randn_like(z1)
                t = torch.rand(len(idx), 1)
                zt = (1.0 - t) * z0 + t * z1
                target_v = z1 - z0
                inp = torch.cat([za[idx], l_vec[idx], zt, t], dim=1)
                loss = (net(inp) - target_v).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        # Calibrate normal deviation threshold (90th percentile on train normal pairs).
        net.eval()
        with torch.no_grad():
            z_pred = torch.zeros_like(zm)
            steps = 4
            for step_i in range(steps):
                t_val = torch.full((n, 1), step_i / steps)
                z_pred = z_pred + net(torch.cat([za, l_vec, z_pred, t_val], dim=1)) / steps
            dev = (zm - z_pred).norm(dim=1)
            q90 = float(dev.quantile(0.90))
            cap = float((m_mat - m_mu).norm(dim=1).quantile(0.95))

        state = dict(
            a_mu=a_mu,
            m_mu=m_mu,
            a_proj=a_proj,
            m_proj=m_proj,
            a_sd=a_sd,
            m_sd=m_sd,
            q90=q90,
            cap=cap,
            net=net.state_dict(),
        )
        return state, dict(status="trained", count=n, q90=q90, cap=cap)

    @torch.no_grad()
    def rectify_mlp(
        self,
        attn_vec: torch.Tensor,
        mlp_vec: torch.Tensor,
        layer_norm: float,
        tau: float = 0.05,
        beta: float = 0.8,
    ):
        """Anisotropically pull opposing MLP write back toward normal co-evolution manifold."""
        s = self.s
        a = attn_vec.detach().float().cpu()
        m = mlp_vec.detach().float().cpu()
        cos = float((a @ m) / (a.norm().clamp_min(1e-8) * m.norm().clamp_min(1e-8)))

        za = ((a - s["a_mu"]) @ s["a_proj"]) / s["a_sd"]
        zm = ((m - s["m_mu"]) @ s["m_proj"]) / s["m_sd"]
        z_pred = torch.zeros_like(zm)
        steps = 4
        l_t = torch.tensor([layer_norm], dtype=torch.float32)
        for step_i in range(steps):
            t_t = torch.tensor([step_i / steps], dtype=torch.float32)
            z_pred = z_pred + self.net(torch.cat([za, l_t, z_pred, t_t])) / steps

        dev_z = zm - z_pred
        dev_norm = float(dev_z.norm())
        if cos >= -tau or dev_norm <= s["q90"]:
            return mlp_vec, dict(cos=cos, dev=dev_norm, triggered=False)

        # Pull back only the excess deviation beyond the 90th-percentile normal shell.
        excess = min(1.0, beta * (dev_norm - s["q90"]) / max(dev_norm, 1e-6))
        delta_m = -excess * ((dev_z * s["m_sd"]) @ s["m_proj"].T)
        d_norm = float(delta_m.norm())
        if d_norm > s["cap"]:
            delta_m = delta_m * (s["cap"] / d_norm)
        edited = (m + delta_m).to(device=mlp_vec.device, dtype=mlp_vec.dtype)
        return edited, dict(cos=cos, dev=dev_norm, excess=excess, triggered=True)


def run_m1_antagonistic_flow(
    ctx,
    tail: list,
    pre: list,
    task: dict,
    model: AntagonisticResidualFlow,
    tau: float = 0.05,
    beta: float = 0.8,
    layers=None,
):
    """Apply M1 Attn-MLP Antagonistic Residual Flow at the code boundary."""
    if layers is None:
        layers = late_layers(ctx)
    n_layers = len(ctx.blocks)
    pos = position(ctx, tail, pre)
    attn_cache = {}
    diag = {}

    with ExitStack() as stack:
        for j in layers:
            block = ctx.blocks[j]
            lnorm = j / max(1, n_layers - 1)

            def _cap_a(mod, args, out, j=j):
                attn_cache[j] = out[0][0, -1].detach()

            def _rectify_m(mod, args, out, j=j, lnorm=lnorm):
                a = attn_cache.pop(j, None)
                if a is None:
                    return out
                edited = out.clone()
                new_m, info = model.rectify_mlp(a, out[0, -1], lnorm, tau=tau, beta=beta)
                edited[0, -1] = new_m
                diag[j] = info
                return edited

            stack.enter_context(hook(block.self_attn, _cap_a))
            stack.enter_context(hook(block.mlp, _rectify_m))

        y = ctx.forward([pre[-1]], pos).logits[0, -1]

    result = finish(ctx, pre, y, task)
    return result, dict(
        method="M1_antagonistic_flow",
        triggered_layers=sum(1 for v in diag.values() if v["triggered"]),
        total_layers=len(layers),
    )


# ---------------------------------------------------------------------------
# M2: Flow-Gated Reversible Suffix RoPE (Retained Idea 2)
# ---------------------------------------------------------------------------

def joint_risk_feature(
    jq: float,
    jp: float,
    antag: dict,
    pivot: torch.Tensor,
    final: torch.Tensor,
) -> torch.Tensor:
    """Joint (history x suffix) dynamics feature combining F14 (Jq/Jp) + F10 (antagonism)."""
    risk = jp / (jq + 1e-6)
    scalars = torch.tensor(
        [
            jq,
            jp,
            min(risk, 20.0),
            jq - jp,
            antag["cos_mean"],
            antag["cos_min"],
            antag["neg_frac"],
            min(antag["ratio_mean"], 20.0),
        ],
        dtype=torch.float32,
    )
    return torch.cat([scalars, pivot.detach().float().cpu(), final.detach().float().cpu()])


class FlowGatedSuffixRoPE:
    """One-Class Flow anomaly scorer on joint dynamics features to gate Suffix RoPE."""

    def __init__(self, state: dict):
        self.s = state
        d = state["proj"].shape[1]
        self.net = _mlp_vf(d + 1, d, width=96)
        self.net.load_state_dict(state["net"])
        self.net.eval()

    @staticmethod
    def fit(normal_features: list, seed: int = 2578202, epochs: int = 32, dim: int = 32):
        """Train One-Class Flow on normal/clean joint dynamics features."""
        if len(normal_features) < 8:
            return None, dict(status="insufficient_supervision", count=len(normal_features))
        torch.manual_seed(seed)
        x = torch.stack(normal_features).float()
        mu = x.mean(0)
        proj = basis(x - mu, min(dim, x.shape[1]))
        z = (x - mu) @ proj
        sd = z.std(0, unbiased=False).clamp_min(1e-4)
        z = z / sd
        d = z.shape[1]

        net = _mlp_vf(d + 1, d, width=96)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
        gen = torch.Generator().manual_seed(seed + 1)

        n = len(normal_features)
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for idx in perm.split(64):
                z1 = z[idx]
                z0 = torch.randn_like(z1)
                t = torch.rand(len(idx), 1)
                zt = (1.0 - t) * z0 + t * z1
                loss = (net(torch.cat([zt, t], dim=1)) - (z1 - z0)).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        net.eval()
        scores = []
        with torch.no_grad():
            for row in z:
                scores.append(FlowGatedSuffixRoPE._score_z(net, row))
        score_t = torch.tensor(scores, dtype=torch.float32)
        thresh = float(score_t.quantile(0.85))
        state = dict(mu=mu, proj=proj, sd=sd, thresh=thresh, net=net.state_dict())
        return state, dict(status="trained", count=n, thresh=thresh)

    @staticmethod
    def _score_z(net: nn.Module, z: torch.Tensor) -> float:
        """Deterministic velocity-consistency anomaly score at t in {0.25, 0.5, 0.75}."""
        errs = []
        for tv in (0.25, 0.5, 0.75):
            t_t = torch.tensor([tv], dtype=torch.float32)
            # Along straight path from origin z0=0 to z, expected velocity is z.
            v_pred = net(torch.cat([tv * z, t_t]))
            errs.append(float((v_pred - z).square().mean()))
        return sum(errs) / len(errs)

    @torch.no_grad()
    def anomaly_score(self, feat: torch.Tensor) -> float:
        s = self.s
        z = ((feat.float().cpu() - s["mu"]) @ s["proj"]) / s["sd"]
        return self._score_z(self.net, z)

    def should_trigger(self, feat: torch.Tensor, jq: float, jq_min: float = 0.02) -> tuple:
        score = self.anomaly_score(feat)
        trigger = (score > self.s["thresh"]) and (jq >= jq_min)
        return trigger, score


def run_m2_flow_gated_rope(
    ctx,
    tails: list,
    events: list,
    tasks: list,
    base: list,
    pair: list,
    gate_model: FlowGatedSuffixRoPE,
    step: int = 32,
    eps: int = 4,
    jq_min: float = 0.02,
):
    """Run M2: probe Jq/Jp + antagonism, gate via One-Class Flow, apply Suffix-Only RoPE."""
    probe_toks = prefix(ctx.tok, "code", False)
    logps = {}
    for d in (0, -step, step):
        for off in (d - eps, d, d + eps):
            vals = []
            for tail in tails:
                prompt(ctx, tail, events, off)
                logits = ctx.forward(probe_toks, ctx.cache.get_seq_length()).logits[0, -1]
                vals.append(logits.float().log_softmax(-1))
            logps[off] = vals
    choice, stats = phase_select(logps, step, eps)
    jq0 = stats["0"]["request"]
    jp0 = stats["0"]["position"]

    # Compute joint dynamics feature from base trace on both sides.
    triggered_any = False
    scores = []
    results = []
    for side, (tail, task, st) in enumerate(zip(tails, tasks, pair)):
        if st is None:
            results.append(base[side])
            scores.append(0.0)
            continue
        antag = antagonism_stats(st.attn, st.mlp)
        feat = joint_risk_feature(jq0, jp0, antag, st.pivot, st.final)
        trig, sc = gate_model.should_trigger(feat, jq=jq0, jq_min=jq_min)
        scores.append(sc)
        if trig and choice != 0:
            triggered_any = True
            # Reversible Suffix-Only RoPE: rotate only during prompt() suffix pass,
            # then generate naturally with restored KV cache (F12).
            y = prompt(ctx, tail, events, choice)
            results.append(finish(ctx, [], y, task))
        else:
            results.append(base[side])

    return results, dict(
        method="M2_flow_gated_rope",
        offset=choice,
        triggered=triggered_any,
        flow_scores=scores,
        jq=jq0,
        jp=jp0,
    )


# ---------------------------------------------------------------------------
# M3b: Counterfactual Bridge Flow (q_null -> q) + RoPE Perturbation Aug
# ---------------------------------------------------------------------------

class CounterfactualBridgeFlow:
    """Conditional Bridge Flow transporting neutral prior h(H, q_null) -> controlled h(H, q)."""

    def __init__(self, state: dict):
        self.s = state
        d = state["h_proj"].shape[1]
        c = state["c_proj"].shape[1]
        self.net = _mlp_vf(c + d + 1, d, width=128)
        self.net.load_state_dict(state["net"])
        self.net.eval()

    @staticmethod
    def fit(
        bridge_rows: list,
        seed: int = 2578203,
        epochs: int = 32,
        dim: int = 64,
        inv_weight: float = 0.25,
    ):
        """Train bridge velocity field on (h_null, h_target, cond, group_id) tuples.

        Rows with the same `group_id` share the same semantic source request S under
        different RoPE layout perturbations R, enforcing layout-invariant transport.
        """
        if len(bridge_rows) < 8:
            return None, dict(status="insufficient_supervision", count=len(bridge_rows))
        torch.manual_seed(seed)
        h0 = torch.stack([r["h_null"] for r in bridge_rows]).float()
        h1 = torch.stack([r["h_target"] for r in bridge_rows]).float()
        cond_raw = torch.stack([r["cond"] for r in bridge_rows]).float()

        h_all = torch.cat([h0, h1], dim=0)
        h_mu = h_all.mean(0)
        c_mu = cond_raw.mean(0)
        h_proj = basis(h_all - h_mu, min(dim, h_all.shape[1]))
        c_proj = basis(cond_raw - c_mu, min(dim, cond_raw.shape[1]))

        z0 = (h0 - h_mu) @ h_proj
        z1 = (h1 - h_mu) @ h_proj
        zc = (cond_raw - c_mu) @ c_proj

        h_sd = torch.cat([z0, z1], dim=0).std(0, unbiased=False).clamp_min(1e-4)
        c_sd = zc.std(0, unbiased=False).clamp_min(1e-4)
        z0 = z0 / h_sd
        z1 = z1 / h_sd
        zc = zc / c_sd

        net = _mlp_vf(zc.shape[1] + z0.shape[1] + 1, z0.shape[1], width=128)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
        gen = torch.Generator().manual_seed(seed + 1)

        n = len(bridge_rows)
        groups = [r.get("group_id", i) for i, r in enumerate(bridge_rows)]
        group_map = {}
        for idx_i, gid in enumerate(groups):
            group_map.setdefault(gid, []).append(idx_i)
        partner = [
            (group_map[gid][(group_map[gid].index(i) + 1) % len(group_map[gid])])
            for i, gid in enumerate(groups)
        ]
        partner_t = torch.tensor(partner, dtype=torch.long)

        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for idx in perm.split(64):
                t = torch.rand(len(idx), 1)
                zt = (1.0 - t) * z0[idx] + t * z1[idx]
                u = z1[idx] - z0[idx]
                v = net(torch.cat([zc[idx], zt, t], dim=1))
                loss_fm = (v - u).square().mean()

                # Layout-invariance regularization across RoPE-perturbed counterparts.
                p_idx = partner_t[idx]
                zt_p = (1.0 - t) * z0[p_idx] + t * z1[p_idx]
                v_p = net(torch.cat([zc[p_idx], zt_p, t], dim=1))
                # Both trajectories should reach the same semantic endpoint z1.
                end_pred = z0[idx] + v
                end_pred_p = z0[p_idx] + v_p
                loss_inv = (end_pred - end_pred_p).square().mean()

                loss = loss_fm + inv_weight * loss_inv
                opt.zero_grad()
                loss.backward()
                opt.step()

        cap = float((h1 - h0).norm(dim=1).quantile(0.95))
        state = dict(
            h_mu=h_mu,
            c_mu=c_mu,
            h_proj=h_proj,
            c_proj=c_proj,
            h_sd=h_sd,
            c_sd=c_sd,
            cap=cap,
            net=net.state_dict(),
        )
        return state, dict(status="trained", count=n, cap=cap)

    @torch.no_grad()
    def predict_correction(
        self,
        h_null: torch.Tensor,
        h_real: torch.Tensor,
        cond: torch.Tensor,
        beta: float = 0.7,
        steps: int = 4,
    ) -> torch.Tensor:
        """Integrate q_null -> q bridge and return bounded residual correction."""
        s = self.s
        z = ((h_null.detach().float().cpu() - s["h_mu"]) @ s["h_proj"]) / s["h_sd"]
        zc = ((cond.detach().float().cpu() - s["c_mu"]) @ s["c_proj"]) / s["c_sd"]
        for step_i in range(steps):
            t_t = torch.tensor([step_i / steps], dtype=torch.float32)
            z = z + self.net(torch.cat([zc, z, t_t])) / steps
        h_hat = (z * s["h_sd"]) @ s["h_proj"].T + s["h_mu"]
        delta = beta * (h_hat - h_real.detach().float().cpu())
        d_norm = float(delta.norm())
        if d_norm > s["cap"]:
            delta = delta * (s["cap"] / d_norm)
        return delta


def collect_bridge_aug_rows(
    ctx,
    tail: list,
    rival_tail: list,
    pre: list,
    events: list,
    group_id: tuple,
    aug_offsets=(0, -32, 32),
):
    """Collect (h_null, h_target, cond) pairs under RoPE layout perturbations for M3b."""
    rows = []
    # Unperturbed clean/target state serves as the layout-invariant endpoint h_target.
    base_trace = capture_decision_trace(ctx, tail, pre)
    h_target = base_trace["final"].cpu()
    n_layers = len(ctx.blocks)
    s_layers = suffix_layers(n_layers)

    for off in aug_offsets:
        with rotated(ctx, events, s_layers, off):
            null_tr = probe_neutral_prior(ctx, tail, rival_tail=rival_tail, pre=pre)
            real_tr = capture_decision_trace(ctx, tail, pre)
        # Condition on the request-delta signal (h_real - h_null) + pivot state.
        cond = torch.cat([real_tr["pivot"].cpu(), (real_tr["final"] - null_tr["final"]).cpu()])
        rows.append(
            dict(
                h_null=null_tr["final"].cpu(),
                h_target=h_target,
                cond=cond,
                group_id=group_id,
                offset=off,
            )
        )
    return rows


def run_m3b_bridge_flow(
    ctx,
    tail: list,
    rival_tail: list,
    pre: list,
    task: dict,
    model: CounterfactualBridgeFlow,
    beta: float = 0.7,
):
    """Apply M3b Counterfactual Bridge Flow at the code decision boundary."""
    null_tr = probe_neutral_prior(ctx, tail, rival_tail=rival_tail, pre=pre)
    real_tr = capture_decision_trace(ctx, tail, pre)
    cond = torch.cat([real_tr["pivot"].cpu(), (real_tr["final"] - null_tr["final"]).cpu()])
    delta = model.predict_correction(null_tr["final"], real_tr["final"], cond, beta=beta)

    pos = position(ctx, tail, pre)
    with inject_final_residual(ctx, delta):
        y = ctx.forward([pre[-1]], pos).logits[0, -1]
    result = finish(ctx, pre, y, task)
    return result, dict(
        method="M3b_bridge_flow",
        delta_norm=float(delta.norm()),
        beta=beta,
    )
