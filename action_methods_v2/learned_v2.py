"""Lightweight trained Round-2 mechanism-native DL methods.

1. V2_rope_stn    : Differentiable RoPE-STN (predicts continuous layout equilibrium alpha).
2. V2_neural_ctrl : Shared-Weight Neural Layer-Wise Feedback Controller (L_pivot+1 .. N-1).
3. V2_alibi_inv   : Learned ALiBi-Inverse Attention Bias Kernel (order-equivariant).
"""

from contextlib import ExitStack
import math
import torch
from torch import nn

from action_control.intervene import finish, position
from action_control.learn import basis
from action_methods.common import late_layers, suffix_layers
from pollution_intervene import hook

from .zero_train_v2 import continuous_rephase_late, secant_root, suffix_attn_balance


# ---------------------------------------------------------------------------
# 1. V2_rope_stn: Spatial Transformer in RoPE Position Space
# ---------------------------------------------------------------------------

def rope_stn_features(early_start: int, late_start: int, seq_len: int, suffix_h: torch.Tensor) -> torch.Tensor:
    """Layout geometry + compressed suffix representation for RoPE-STN."""
    denom = float(max(1, seq_len))
    geom = torch.tensor(
        [
            early_start / denom,
            late_start / denom,
            (late_start - early_start) / denom,
            (seq_len - late_start) / denom,
            (seq_len - early_start) / denom,
        ],
        dtype=torch.float32,
    )
    return torch.cat([geom, suffix_h.detach().float().cpu()])


class RoPESTN:
    """Predicts continuous equilibrium RoPE shift alpha in [-0.25, 1.25] from layout + suffix."""

    def __init__(self, state: dict):
        self.s = state
        in_dim = 5 + state["proj"].shape[1]
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.net.load_state_dict(state["net"])
        self.net.eval()

    @staticmethod
    def fit(rows: list, seed: int = 2578301, epochs: int = 40, dim: int = 32):
        """Train on (feat, alpha_target) pairs collected on train families."""
        if len(rows) < 6:
            return None, dict(status="insufficient_supervision", count=len(rows))
        torch.manual_seed(seed)
        feats = torch.stack([r["feat"] for r in rows]).float()
        targets = torch.tensor([r["alpha_target"] for r in rows], dtype=torch.float32).unsqueeze(1)

        geom = feats[:, :5]
        hid = feats[:, 5:]
        mu = hid.mean(0)
        proj = basis(hid - mu, min(dim, hid.shape[1]))
        zh = (hid - mu) @ proj
        sd = zh.std(0, unbiased=False).clamp_min(1e-4)
        x = torch.cat([geom, zh / sd], dim=1)

        net = nn.Sequential(
            nn.Linear(x.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # Initialize output bias near mean target alpha for fast stable convergence.
        nn.init.zeros_(net[-1].weight)
        nn.init.constant_(net[-1].bias, float(targets.mean()))

        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        gen = torch.Generator().manual_seed(seed + 1)
        n = len(rows)
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for idx in perm.split(32):
                pred = torch.sigmoid(net(x[idx])) * 1.5 - 0.25  # [-0.25, 1.25]
                loss = (pred - targets[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        state = dict(mu=mu, proj=proj, sd=sd, net=net.state_dict())
        return state, dict(status="trained", count=n, mean_alpha=float(targets.mean()))

    @torch.no_grad()
    def predict_alpha(self, feat: torch.Tensor) -> float:
        s = self.s
        f = feat.detach().float().cpu()
        geom = f[:5]
        zh = ((f[5:] - s["mu"]) @ s["proj"]) / s["sd"]
        x = torch.cat([geom, zh], dim=0).unsqueeze(0)
        val = float((torch.sigmoid(self.net(x)) * 1.5 - 0.25).item())
        return max(-0.25, min(1.25, val))


def run_v2_rope_stn(ctx, tail: list, events: list, task: dict, stn: RoPESTN):
    """Predict continuous alpha with RoPE-STN and apply reversible Suffix RoPE."""
    layers = list(suffix_layers(len(ctx.blocks)))
    # Lightweight suffix state capture at layer L//3 - 1
    cap_layer = max(0, layers[0] - 1)
    holder = {}

    def _cap(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        holder["h"] = h[0, -1].detach().float().cpu()

    with hook(ctx.blocks[cap_layer], _cap):
        ctx.forward(tail)

    feat = rope_stn_features(min(events[0]), min(events[1]), ctx.cut, holder["h"])
    alpha = stn.predict_alpha(feat)
    with continuous_rephase_late(ctx, events, layers, alpha, symmetric=True):
        y = ctx.forward(tail).logits[0, -1]
    result = finish(ctx, [], y, task)
    return result, dict(method="V2_rope_stn", alpha=alpha)


# ---------------------------------------------------------------------------
# 2. V2_neural_ctrl: Shared-Weight Neural Layer-Wise Feedback Controller
# ---------------------------------------------------------------------------

class _RecurrentGainNet(nn.Module):
    """Shared-weight GRU controller outputting per-layer (u_attn, u_mlp) gain modulations."""

    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRUCell(in_dim, hidden)
        self.head = nn.Linear(hidden, 2)
        # Zero-init guarantees identity (u_attn=0, u_mlp=0) at initialization.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, seq_x: torch.Tensor):
        # seq_x: [B, T, in_dim]
        bsz, steps, _ = seq_x.shape
        h = seq_x.new_zeros((bsz, self.gru.hidden_size))
        outs = []
        for t in range(steps):
            h = self.gru(seq_x[:, t, :], h)
            # Bounded gains: u_attn in [-0.5, 0.5], u_mlp in [0, 0.8] damping
            raw = self.head(h)
            u_attn = 0.5 * torch.tanh(raw[:, 0])
            u_mlp = 0.8 * torch.sigmoid(raw[:, 1] - 2.0)  # starts near ~0.09, near identity
            outs.append(torch.stack([u_attn, u_mlp], dim=-1))
        return torch.stack(outs, dim=1)  # [B, T, 2]


class NeuralFeedbackController:
    """Controls late-layer Attn/MLP residual gains to prevent F9 mid-to-late drift."""

    def __init__(self, state: dict):
        self.s = state
        self.net = _RecurrentGainNet(state["in_dim"], hidden=32)
        self.net.load_state_dict(state["net"])
        self.net.eval()

    @staticmethod
    def _layer_summary(h: torch.Tensor, da: torch.Tensor, dm: torch.Tensor, lnorm: float) -> torch.Tensor:
        hf, af, mf = h.float(), da.float(), dm.float()
        nh = hf.norm().clamp_min(1e-8)
        na = af.norm().clamp_min(1e-8)
        nm = mf.norm().clamp_min(1e-8)
        return torch.tensor(
            [
                lnorm,
                float((af @ mf) / (na * nm)),
                float((hf @ af) / (nh * na)),
                float((hf @ mf) / (nh * nm)),
                float(torch.log(nm / na)),
                float(torch.log(nm / nh)),
            ],
            dtype=torch.float32,
        )

    @staticmethod
    def fit(trajectories: list, seed: int = 2578302, epochs: int = 40):
        """Train controller on trajectory dicts with keys:
        summaries [T, 6], attn_proj [T], mlp_proj [T], init_margin (float), target_sign (+1/-1).

        attn_proj[t] = <Delta_Attn_t, w_gold - w_rival>, mlp_proj[t] = <Delta_MLP_t, w_gold - w_rival>.
        Simulates controlled margin trajectory C_end = init_margin + sum_t [(1+u_a)*a_t + (1-u_m)*m_t].
        """
        if len(trajectories) < 8:
            return None, dict(status="insufficient_supervision", count=len(trajectories))
        torch.manual_seed(seed)
        seqs = torch.stack([r["summaries"] for r in trajectories]).float()  # [N, T, 6]
        a_p = torch.stack([r["attn_proj"] for r in trajectories]).float()   # [N, T]
        m_p = torch.stack([r["mlp_proj"] for r in trajectories]).float()    # [N, T]
        init_m = torch.tensor([r["init_margin"] for r in trajectories], dtype=torch.float32)

        in_dim = seqs.shape[-1]
        net = _RecurrentGainNet(in_dim, hidden=32)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        gen = torch.Generator().manual_seed(seed + 1)
        n = len(trajectories)

        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for idx in perm.split(32):
                gains = net(seqs[idx])  # [B, T, 2]
                u_a, u_m = gains[:, :, 0], gains[:, :, 1]
                controlled = init_m[idx] + ((1.0 + u_a) * a_p[idx] + (1.0 - u_m) * m_p[idx]).sum(dim=1)
                # Push margin positive with softplus + L2 regularization on control effort
                loss_margin = torch.nn.functional.softplus(2.0 - controlled).mean()
                loss_reg = 0.05 * (u_a.square().mean() + u_m.square().mean())
                loss = loss_margin + loss_reg
                opt.zero_grad()
                loss.backward()
                opt.step()

        state = dict(in_dim=in_dim, net=net.state_dict())
        return state, dict(status="trained", count=n)

    @torch.no_grad()
    def step_control(self, summary_vec: torch.Tensor, h_prev=None):
        """Online single-layer step during forward pass."""
        if h_prev is None:
            h_prev = torch.zeros((1, self.net.gru.hidden_size), dtype=torch.float32)
        h_next = self.net.gru(summary_vec.float().cpu().unsqueeze(0), h_prev)
        raw = self.net.head(h_next)
        u_a = float(0.5 * torch.tanh(raw[0, 0]))
        u_m = float(0.8 * torch.sigmoid(raw[0, 1] - 2.0))
        return u_a, u_m, h_next


def run_v2_neural_ctrl(ctx, tail: list, pre: list, task: dict, ctrl: NeuralFeedbackController):
    """Apply shared-weight neural feedback controller online across late layers."""
    layers = late_layers(ctx)
    n_layers = len(ctx.blocks)
    pos = position(ctx, tail, pre)
    cache = {}
    ctrl_state = {"h": None, "u_attn": [], "u_mlp": []}

    with ExitStack() as stack:
        for j in layers:
            block = ctx.blocks[j]
            lnorm = j / max(1, n_layers - 1)

            def _pre_block(mod, args, j=j):
                cache[("h", j)] = args[0][0, -1].detach()

            def _post_attn(mod, args, out, j=j):
                z = out[0]
                cache[("a", j)] = z[0, -1].detach()
                # Scale attention by last-step u_attn if available, else compute at MLP hook
                return out

            def _post_mlp(mod, args, out, j=j, lnorm=lnorm):
                h_in = cache.pop(("h", j), None)
                a_vec = cache.pop(("a", j), None)
                if h_in is None or a_vec is None:
                    return out
                m_vec = out[0, -1].detach()
                s_vec = NeuralFeedbackController._layer_summary(h_in, a_vec, m_vec, lnorm)
                u_a, u_m, h_next = ctrl.step_control(s_vec, ctrl_state["h"])
                ctrl_state["h"] = h_next
                ctrl_state["u_attn"].append(u_a)
                ctrl_state["u_mlp"].append(u_m)
                edited = out.clone()
                # Apply both MLP damping (-u_m * m) and Attn reinforcement (+u_a * a) at residual join
                edited[0, -1] = ((1.0 - u_m) * m_vec.float() + u_a * a_vec.float()).to(out.dtype)
                return edited

            stack.callback(block.register_forward_pre_hook(_pre_block).remove)
            stack.enter_context(hook(block.self_attn, _post_attn))
            stack.enter_context(hook(block.mlp, _post_mlp))

        y = ctx.forward([pre[-1]], pos).logits[0, -1]

    result = finish(ctx, pre, y, task)
    return result, dict(
        method="V2_neural_ctrl",
        mean_u_attn=sum(ctrl_state["u_attn"]) / max(1, len(ctrl_state["u_attn"])),
        mean_u_mlp=sum(ctrl_state["u_mlp"]) / max(1, len(ctrl_state["u_mlp"])),
    )


# ---------------------------------------------------------------------------
# 3. V2_alibi_inv: Learned ALiBi-Inverse Attention Bias Kernel
# ---------------------------------------------------------------------------

class LearnedALiBiInverse:
    """Tiny 1D kernel predicting attention logit bias to cancel nonlinear RoPE layout bias."""

    def __init__(self, state: dict):
        self.s = state
        self.net = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.net.load_state_dict(state["net"])
        self.net.eval()

    @staticmethod
    def pair_features(early_start: int, late_start: int, seq_len: int) -> torch.Tensor:
        d = float(max(1, seq_len))
        return torch.tensor(
            [
                early_start / d,
                late_start / d,
                (late_start - early_start) / d,
                (seq_len - late_start) / d,
            ],
            dtype=torch.float32,
        )

    @staticmethod
    def fit(rows: list, seed: int = 2578303, epochs: int = 50):
        """Train 1D kernel on (geom_feat, bias_target) where bias_target = -log(a_E / a_L)."""
        if len(rows) < 6:
            return None, dict(status="insufficient_supervision", count=len(rows))
        torch.manual_seed(seed)
        x = torch.stack([r["geom"] for r in rows]).float()
        y = torch.tensor([r["bias_target"] for r in rows], dtype=torch.float32).unsqueeze(1)

        net = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-2)
        gen = torch.Generator().manual_seed(seed + 1)
        n = len(rows)
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for idx in perm.split(32):
                pred = 3.0 * torch.tanh(net(x[idx]))  # bounded [-3, 3] logit bias
                loss = (pred - y[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        state = dict(net=net.state_dict(), mean_bias=float(y.mean()))
        return state, dict(status="trained", count=n, mean_bias=float(y.mean()))

    @torch.no_grad()
    def predict_bias(self, early_start: int, late_start: int, seq_len: int) -> float:
        x = self.pair_features(early_start, late_start, seq_len).unsqueeze(0)
        return float((3.0 * torch.tanh(self.net(x))).item())


def run_v2_alibi_inv(ctx, tail: list, events: list, task: dict, kernel: LearnedALiBiInverse):
    """Apply learned ALiBi-Inverse additive attention bias on early/late spans during Suffix pass."""
    early_span, late_span = list(events[0]), list(events[1])
    bias = kernel.predict_bias(min(early_span), min(late_span), ctx.cut)
    # Construct additive 4D attention mask for the suffix pass over [0 .. cut + len(tail))
    q_len = len(tail)
    kv_len = ctx.cut + q_len
    dtype = next(ctx.model.parameters()).dtype
    neg_inf = torch.finfo(dtype).min

    mask = torch.zeros((1, 1, q_len, kv_len), device=ctx.device, dtype=dtype)
    # Causal upper triangle on the suffix-to-suffix block
    tri = torch.triu(torch.full((q_len, q_len), neg_inf, device=ctx.device, dtype=dtype), diagonal=1)
    mask[:, :, :, ctx.cut :] = tri

    # Symmetric cancellation: +bias/2 on early_span, -bias/2 on late_span
    if abs(bias) > 1e-5:
        e_idx = torch.tensor(early_span, device=ctx.device, dtype=torch.long)
        l_idx = torch.tensor(late_span, device=ctx.device, dtype=torch.long)
        mask[:, :, :, e_idx] = 0.5 * bias
        mask[:, :, :, l_idx] = -0.5 * bias

    ctx.cache.crop(ctx.cut)
    y = ctx.model(
        torch.tensor([tail], device=ctx.device, dtype=torch.long),
        past_key_values=ctx.cache,
        attention_mask=mask,
        use_cache=True,
        logits_to_keep=1,
    ).logits[0, -1]
    result = finish(ctx, [], y, task)
    return result, dict(method="V2_alibi_inv", bias=bias)
