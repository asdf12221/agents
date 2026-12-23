"""Role-conditioned Flow Matching, antithetic residual scoring, CNF log-density, and calibration."""

import math
import numpy as np
import torch
from torch import nn

from . import DATA_GRID, FIELD_TO_ID, MID_GRID, ROLE_COMPETE, ROLE_USE


class FeatureProjector:
    """Train-only SVD projection of write directions + z-score standardization of Z_i."""

    def __init__(self, state: dict):
        self.s = state

    @staticmethod
    def fit(event_records: list, dir_dim: int = 8):
        """Fit SVD bases and mean/std strictly on training records."""
        def _fit_basis(vecs: torch.Tensor, k: int):
            mu = vecs.mean(0)
            centered = vecs - mu
            k_eff = min(k, centered.shape[0], centered.shape[1])
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            return mu, vh[:k_eff].T.contiguous()

        if "target" in event_records[0]:
            state = {"context_dim": 0}
            for key in ("target", "context"):
                if key not in event_records[0]:
                    continue
                columns = zip(*(r[key] for r in event_records))
                bases, parts = [], []
                for i, vectors in enumerate(columns):
                    mat = torch.stack(vectors).float()
                    if i:
                        mu, proj = _fit_basis(mat, dir_dim)
                        bases.append((mu, proj))
                        mat = (mat - mu) @ proj
                    parts.append(mat)
                raw = torch.cat(parts, 1)
                state[key] = (bases, raw.mean(0), raw.std(0, unbiased=False).clamp_min(1e-4))
                state["dim" if key == "target" else "context_dim"] = raw.shape[1]
            return FeatureProjector(state)

        d0n = torch.stack([r["dir_s0_null"] for r in event_records]).float()
        d0d = torch.stack([r["dir_s0_delta"] for r in event_records]).float()
        d1n = torch.stack([r["dir_s1_null"] for r in event_records]).float()
        d1d = torch.stack([r["dir_s1_delta"] for r in event_records]).float()

        bases = {}
        for name, mat in (("d0n", d0n), ("d0d", d0d), ("d1n", d1n), ("d1d", d1d)):
            mu, proj = _fit_basis(mat, dir_dim)
            bases[name] = (mu, proj)

        raw = torch.stack([FeatureProjector._encode_raw(r, bases) for r in event_records]).float()
        z_mu = raw.mean(0)
        z_sd = raw.std(0, unbiased=False).clamp_min(1e-4)

        state = dict(
            bases={k: dict(mu=v[0], proj=v[1]) for k, v in bases.items()},
            z_mu=z_mu,
            z_sd=z_sd,
            dim=int(raw.shape[1]),
        )
        return FeatureProjector(state)

    @staticmethod
    def _encode_raw(rec: dict, bases: dict) -> torch.Tensor:
        def _proj(vec, key):
            b = bases[key]
            mu, p = (b["mu"], b["proj"]) if isinstance(b, dict) else b
            return (vec.float() - mu) @ p

        parts = [
            rec["scalar_null"].float(),
            rec["scalar_delta"].float(),
            _proj(rec["dir_s0_null"], "d0n"),
            _proj(rec["dir_s0_delta"], "d0d"),
            _proj(rec["dir_s1_null"], "d1n"),
            _proj(rec["dir_s1_delta"], "d1d"),
        ]
        return torch.cat(parts, dim=0)

    def encode(self, rec, key):
        bases, mean, sd = self.s[key]
        scalar, *dirs = rec[key]
        assert len(dirs) == len(bases)
        parts = [(d.float()-mu) @ proj for d, (mu, proj) in zip(dirs, bases)]
        return (torch.cat([scalar.float(), *parts]) - mean) / sd

    def transform(self, rec: dict) -> torch.Tensor:
        if "target" in self.s:
            return self.encode(rec, "target")
        raw = self._encode_raw(rec, self.s["bases"])
        return ((raw - self.s["z_mu"]) / self.s["z_sd"]).float()


class ConditionalVelocityNet(nn.Module):
    """Shared conditional velocity field v_theta(Z_t, t, r, c)."""

    def __init__(self, z_dim: int, n_fields: int = 3, use_pos_control: bool = False, hidden: int = 128, context_dim: int = 0):
        super().__init__()
        self.z_dim = z_dim
        self.n_fields = n_fields
        self.use_pos_control = use_pos_control
        cond_dim = 2 + n_fields + (2 if use_pos_control else 0)  # role(2) + field(n_fields) [+ pos(2)]
        in_dim = z_dim + 1 + cond_dim + context_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # z_t: [B, D], t: [B, 1], cond: [B, C]
        return self.net(torch.cat([z_t, t, cond], dim=-1))


def build_cond_vector(
    role: int,
    field_id: int,
    n_fields: int = 3,
    use_pos_control: bool = False,
    rel_start: float = 0.0,
    rel_len: float = 0.0,
) -> torch.Tensor:
    r_vec = [1.0 if role == ROLE_USE else 0.0, 1.0 if role == ROLE_COMPETE else 0.0]
    f_vec = [1.0 if k == field_id else 0.0 for k in range(n_fields)]
    if use_pos_control:
        return torch.tensor(r_vec + f_vec + [float(rel_start), float(rel_len)], dtype=torch.float32)
    return torch.tensor(r_vec + f_vec, dtype=torch.float32)


def exact_divergence(fn, z: torch.Tensor) -> torch.Tensor:
    """Exact trace(dv/dz) for moderate dimension D. z: [B, D] with requires_grad."""
    z = z.detach().requires_grad_(True)
    v = fn(z)
    div = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
    for d in range(z.shape[1]):
        grad_d = torch.autograd.grad(v[:, d].sum(), z, create_graph=False, retain_graph=(d < z.shape[1] - 1))[0]
        div = div + grad_d[:, d]
    return div.detach()


def hutchinson_divergence(fn, z: torch.Tensor, eps_probes: torch.Tensor) -> torch.Tensor:
    """Paired Rademacher Hutchinson trace estimator for high-dim D. eps_probes: [K, B, D]."""
    z = z.detach().requires_grad_(True)
    v = fn(z)
    est = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
    k = eps_probes.shape[0]
    for m in range(k):
        e = eps_probes[m]
        vjp = torch.autograd.grad((v * e).sum(), z, create_graph=False, retain_graph=(m < k - 1))[0]
        est = est + (vjp * e).sum(dim=-1)
    return (est / float(k)).detach()


def cnf_log_prob_reverse_ode(
    vel_fn,
    z1: torch.Tensor,
    steps: int = 16,
    exact_max_dim: int = 64,
    hutch_probes: int = 8,
    seed: int = 2578401,
) -> tuple:
    """Compute conditional CNF log-density along forward time t: 0 -> 1 via reverse Heun ODE (t: 1 -> 0).

    Forward continuity equation:
      d(log p_t(z_t))/dt = -div_z v(z_t, t)
    Therefore:
      log p_1(z_1) = log p_0(z_0) - int_0^1 div_z v(z_t, t) dt

    Integrates backward from t=1 to t=0 using step h = 1/steps > 0:
      z_{t-h} = z_t - h * v_avg
      int_0^1 div_z v(z_t, t) dt  ~=  sum_s h * div_avg
    Returns (log_prob [B], latent_sq_norm [B], int_div [B]).
    """
    if steps < 1 or hutch_probes < 1:
        raise ValueError("Positive steps and trace probes required")
    bsz, dim = z1.shape
    z = z1.detach().float().clone()
    h = 1.0 / float(steps)
    int_div = torch.zeros(bsz, device=z.device, dtype=z.dtype)

    use_exact = dim <= exact_max_dim
    probes = None
    if not use_exact:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # e and -e give identical quadratic forms. Share independent probes across roles.
        rad = torch.randint(0, 2, (hutch_probes, 1, dim), generator=gen)
        probes = (2 * rad.float() - 1).to(z.device).expand(-1, bsz, -1)

    def _div(z_cur, t_scalar):
        def _f(x):
            t_col = torch.full((x.shape[0], 1), t_scalar, device=x.device, dtype=x.dtype)
            return vel_fn(x, t_col)

        if use_exact:
            return exact_divergence(_f, z_cur)
        return hutchinson_divergence(_f, z_cur, probes)

    for s in range(steps):
        t_hi = 1.0 - s * h
        t_lo = 1.0 - (s + 1) * h
        with torch.no_grad():
            t_hi_col = torch.full((bsz, 1), t_hi, device=z.device, dtype=z.dtype)
            v1 = vel_fn(z, t_hi_col)
            z_pred = z - h * v1
            t_lo_col = torch.full((bsz, 1), t_lo, device=z.device, dtype=z.dtype)
            v2 = vel_fn(z_pred, t_lo_col)
            z_next = z - 0.5 * h * (v1 + v2)
        # Midpoint / trapezoidal divergence accumulation over [t_lo, t_hi]
        with torch.enable_grad():
            d1 = _div(z, t_hi)
            d2 = _div(z_next, t_lo)
        int_div = int_div + 0.5 * h * (d1 + d2)
        z = z_next

    latent_sq = (z * z).sum(dim=-1)
    log_p0 = -0.5 * (latent_sq + dim * math.log(2.0 * math.pi))
    log_p1 = log_p0 - int_div
    return log_p1.detach(), latent_sq.detach(), int_div.detach()


class RoleFlowModel:
    """Role-conditioned Flow Matching model with antithetic velocity + CNF density scoring."""

    def __init__(self, state: dict):
        self.s = state
        self.proj = FeatureProjector(state["projector"])
        self.use_pos_control = bool(state.get("use_pos_control", False))
        self.n_fields = int(state.get("n_fields", len(FIELD_TO_ID)))
        self.net = ConditionalVelocityNet(
            z_dim=state["projector"]["dim"],
            context_dim=self.proj.s.get("context_dim", 0),
            n_fields=self.n_fields,
            use_pos_control=self.use_pos_control,
            hidden=int(state.get("hidden", 128)),
        )
        self.net.load_state_dict(state["net"])
        self.net.eval()

    @staticmethod
    def fit(
        rows: list,
        dir_dim: int = 8,
        hidden: int = 128,
        epochs: int = 60,
        lr: float = 3e-3,
        seed: int = 2578401,
        use_pos_control: bool = False,
    ):
        """Train shared conditional velocity field on normal switched-reference event rows.

        Each row has keys: event_rec (dict), role (0/1), field_id (int).
        """
        if len(rows) < 8:
            return None, dict(status="insufficient_supervision", count=len(rows))
        torch.manual_seed(seed)
        proj = FeatureProjector.fit([r["event_rec"] for r in rows], dir_dim=dir_dim)
        n_fields = len(FIELD_TO_ID)

        z_all = torch.stack([proj.transform(r["event_rec"]) for r in rows]).float()
        c_all = torch.stack(
            [
                build_cond_vector(
                    r["role"],
                    r["field_id"],
                    n_fields=n_fields,
                    use_pos_control=use_pos_control,
                    rel_start=r["event_rec"].get("rel_start", 0.0),
                    rel_len=r["event_rec"].get("rel_len", 0.0),
                )
                for r in rows
            ]
        ).float()

        if proj.s.get("context_dim"):
            extra = torch.stack([proj.encode(r["event_rec"], "context") for r in rows])
            c_all = torch.cat([c_all, extra], 1)
        net = ConditionalVelocityNet(
            context_dim=proj.s.get("context_dim", 0),
            z_dim=proj.s["dim"],
            n_fields=n_fields,
            use_pos_control=use_pos_control,
            hidden=hidden,
        )
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
        gen = torch.Generator().manual_seed(seed + 1)
        n = len(rows)
        final_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            ep_loss, batches = 0.0, 0
            for idx in perm.split(64):
                z1 = z_all[idx]
                cond = c_all[idx]
                t = torch.rand((len(idx), 1), generator=gen)
                eps = torch.randn(z1.shape, generator=gen)
                z_t = (1.0 - t) * eps + t * z1
                v_pred = net(z_t, t, cond)
                loss = (v_pred - (z1 - eps)).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                batches += 1
            final_loss = ep_loss / max(1, batches)

        state = dict(
            projector=proj.s,
            net=net.state_dict(),
            hidden=hidden,
            n_fields=n_fields,
            use_pos_control=use_pos_control,
        )
        return RoleFlowModel(state), dict(
            status="trained",
            count=n,
            z_dim=proj.s["dim"],
            final_loss=final_loss,
            use_pos_control=use_pos_control,
        )

    def _cond_for(self, rec: dict, role: int, field_id: int) -> torch.Tensor:
        base = build_cond_vector(
            role,
            field_id,
            n_fields=self.n_fields,
            use_pos_control=self.use_pos_control,
            rel_start=rec.get("rel_start", 0.0),
            rel_len=rec.get("rel_len", 0.0),
        )

        if self.proj.s.get("context_dim"):
            return torch.cat([base, self.proj.encode(rec, "context")])
        return base

    @torch.no_grad()
    def score_velocity_antithetic(
        self,
        rec: dict,
        field_id: int,
        grid: tuple = MID_GRID,
        n_pairs: int = 8,
        seed: int = 2578402,
    ) -> dict:
        """Antithetic paired-noise velocity residual A_i(r) shared across both roles."""
        z1 = self.proj.transform(rec)  # [D]
        dim = z1.shape[0]
        gen = torch.Generator().manual_seed(seed)
        eps_pos = torch.randn((n_pairs, dim), generator=gen)
        eps = torch.cat([eps_pos, -eps_pos], dim=0)  # [2*n_pairs, D]
        n_eps = eps.shape[0]

        z1_rep = z1.unsqueeze(0).expand(n_eps, dim)
        target = z1_rep - eps

        out = {}
        for r_name, r_id in (("use", ROLE_USE), ("compete", ROLE_COMPETE)):
            cond = self._cond_for(rec, r_id, field_id).unsqueeze(0).expand(n_eps, -1)
            acc = 0.0
            for tv in grid:
                t_col = torch.full((n_eps, 1), float(tv))
                z_t = (1.0 - float(tv)) * eps + float(tv) * z1_rep
                v_pred = self.net(z_t, t_col, cond)
                acc += float((v_pred - target).square().sum(dim=-1).mean().item())
            out[r_name] = acc / float(len(grid))
        return out

    def score_cnf_density(
        self,
        rec: dict,
        field_id: int,
        steps: int = 12,
        seed: int = 2578403,
    ) -> dict:
        """Conditional CNF negative log-density -log p_r(Z_i) and latent-norm ablation ||z_0||^2."""
        z1 = self.proj.transform(rec).unsqueeze(0)  # [1, D]
        nll, lnorm = {}, {}
        for r_name, r_id in (("use", ROLE_USE), ("compete", ROLE_COMPETE)):
            cond = self._cond_for(rec, r_id, field_id).unsqueeze(0)
            log_p, z0_sq, _ = cnf_log_prob_reverse_ode(
                lambda x, t_col, c=cond: self.net(x, t_col, c.expand(x.shape[0], -1)),
                z1,
                steps=steps,
                seed=seed,
            )
            nll[r_name] = float(-log_p[0].item())
            lnorm[r_name] = float(z0_sq[0].item())
        return dict(cnf_nll=nll, latent_norm=lnorm)

    def score_many(self, records, field_id, cnf_steps=12, batch_size=64):
        """Batch independent events and roles in the expensive trace computation."""
        results = []
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            z = torch.stack([self.proj.transform(r) for r in batch]).repeat_interleave(2, 0)
            cond = torch.stack([self._cond_for(r, role, field_id)
                                for r in batch for role in (ROLE_USE, ROLE_COMPETE)])
            lp, energy, _ = cnf_log_prob_reverse_ode(
                lambda x, t: self.net(x, t, cond), z, steps=cnf_steps, seed=2578403)
            for i, rec in enumerate(batch):
                j = 2 * i
                results.append(dict(
                    vel_mid=self.score_velocity_antithetic(rec, field_id, grid=MID_GRID),
                    vel_data=self.score_velocity_antithetic(rec, field_id, grid=DATA_GRID),
                    cnf_nll=dict(use=-float(lp[j]), compete=-float(lp[j+1])),
                    latent_norm=dict(use=float(energy[j]), compete=float(energy[j+1])),
                ))
        return results

    def score_event_all(self, rec: dict, field_id: int, cnf_steps: int = 12) -> dict:
        """Compute all four raw anomaly proxies for both roles on one event."""
        vel_mid = self.score_velocity_antithetic(rec, field_id, grid=MID_GRID)
        vel_data = self.score_velocity_antithetic(rec, field_id, grid=DATA_GRID)
        cnf = self.score_cnf_density(rec, field_id, steps=cnf_steps)
        return dict(
            vel_mid=vel_mid,
            vel_data=vel_data,
            cnf_nll=cnf["cnf_nll"],
            latent_norm=cnf["latent_norm"],
        )


class RoleCalibrator:
    """Empirical percentile calibration per (scorer, role, field) on independent normal split."""

    def __init__(self, ref_sorted: dict, high_q: float = 0.90, margin_q: float = 0.25):
        self.ref = ref_sorted  # {(scorer, role_name, field_id): sorted np.ndarray}
        self.high_q = high_q
        self.margin_q = margin_q

    @staticmethod
    def fit(cal_scores: list, high_q: float = 0.90, margin_q: float = 0.25):
        """cal_scores: list of dicts with keys 'scores' (output of score_event_all), 'role_name', 'field_id'."""
        buckets = {}
        for row in cal_scores:
            rn = row["role_name"]
            fid = row["field_id"]
            for scorer, vals in row["scores"].items():
                key = (scorer, rn, fid)
                buckets.setdefault(key, []).append(float(vals[rn]))
        ref_sorted = {k: np.sort(np.asarray(v, dtype=np.float64)) for k, v in buckets.items()}
        return RoleCalibrator(ref_sorted, high_q=high_q, margin_q=margin_q)

    def percentile(self, scorer: str, role_name: str, field_id: int, raw_val: float) -> float:
        arr = self.ref.get((scorer, role_name, field_id))
        if arr is None or len(arr) == 0:
            raise ValueError("Missing calibration stratum")
        if not math.isfinite(raw_val) or not np.isfinite(arr).all():
            raise ValueError("Non-finite anomaly score")
        rank = int(np.searchsorted(arr, raw_val, side="right"))
        return float(rank) / float(len(arr))

    def calibrate_event(self, raw_scores: dict, field_id: int) -> dict:
        """Return calibrated A_tilde(use), A_tilde(compete), P_i, and 4-quadrant status per scorer."""
        out = {}
        for scorer, vals in raw_scores.items():
            a_use = self.percentile(scorer, "use", field_id, vals["use"])
            a_comp = self.percentile(scorer, "compete", field_id, vals["compete"])
            p_i = a_comp - a_use
            high_u = a_use >= self.high_q
            high_c = a_comp >= self.high_q
            if high_u and high_c:
                quad = "ood"
            elif high_c and (not high_u) and p_i >= self.margin_q:
                quad = "like_use_high_compete_resid"
            elif high_u and (not high_c):
                quad = "like_compete_high_use_resid"
            else:
                quad = "typical_or_uncertain"
            out[scorer] = dict(
                a_use=a_use,
                a_compete=a_comp,
                p_use=p_i,
                quad=quad,
                raw_use=float(vals["use"]),
                raw_compete=float(vals["compete"]),
            )
        return out
