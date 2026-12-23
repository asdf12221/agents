"""Train-only subspaces and matched conditional write students. No test-time teacher."""

from pathlib import Path
import torch
from torch import nn


def examples_from_replay(base, arms, samples, family):
    from .intervene import correct

    if len(samples) != 2:
        return []
    # Require a successful native call PAIR on both the module replay and the
    # cheaper aggregate injection, including all fields and the generated suffix.
    valid = correct(arms["replay"]) and correct(arms["bridge"])
    records = []
    for side, (x, change) in enumerate(samples):
        if base[side]["choice"] == "correct":
            kind, target = "identity", torch.zeros_like(change)
        elif valid:
            kind = "full_success" if correct(arms["full"]) else "full_failure"
            target = change
        else:
            continue
        records.append(dict(family=family, side=side, kind=kind, x=x, target=target))
    return records


def basis(x, dim):
    rank = min(dim, *x.shape)
    # Uncentred because zero correction has a specific operational meaning.
    if min(x.shape) <= dim:
        return torch.linalg.svd(x, full_matrices=False).Vh.T.contiguous()
    return torch.pca_lowrank(x, q=rank, center=False, niter=4)[2].contiguous()


def architecture(k, d):
    # Equal parameter budget. Both receive the same factual features.
    return nn.Sequential(nn.Linear(k + d + 1, 128), nn.SiLU(),
                         nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, d))


class Student:
    def __init__(self, state):
        self.s, self.net = state, None
        if state["mode"] in ("mlp", "flow"):
            self.net = architecture(state["xproj"].shape[1], state["yproj"].shape[1])
            self.net.load_state_dict(state["net"])
            self.net.eval()

    @torch.no_grad()
    def predict(self, x):
        s = self.s
        cond = ((x.float() - s["mu"]) @ s["xproj"]) / s["sd"]
        if "gate" in s and (cond @ s["gate"][:-1] + s["gate"][-1]).item() < 0:
            return torch.zeros(s["yproj"].shape[0])
        if s["mode"] == "mean":
            z = s["mean"]
        elif s["mode"] == "linear":
            z = cond @ s["W"] + s["mean"]
        else:
            z = torch.zeros(s["yproj"].shape[1])
            steps = 4 if s["mode"] == "flow" else 1
            for j in range(steps):
                z += self.net(torch.cat([cond, z, z.new_tensor([j / steps])])) / steps
        y = (z * s["scale"]) @ s["yproj"].T
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite student prediction")
        return y * (s["cap"] / y.norm().clamp_min(1e-8)).clamp_max(1)


def train(rows, mode, seed, epochs):
    torch.manual_seed(seed)
    x = torch.stack([r["x"] for r in rows]).float()
    y = torch.stack([r["target"] for r in rows]).float()
    pos = torch.tensor([r["kind"] != "identity" for r in rows])
    mu = x.mean(0)
    px, py = basis(x - mu, 96), basis(y[pos], 64)
    c = (x - mu) @ px
    sd = c.std(0, unbiased=False).clamp_min(1e-4)
    c = c / sd
    scale = (y[pos] @ py).square().mean().sqrt().clamp_min(1e-6)
    target = (y @ py) / scale
    weights = torch.where(pos, 0.5 / pos.sum(), 0.5 / (~pos).sum())
    state = dict(mode=mode, xproj=px, yproj=py, sd=sd, mu=mu, scale=scale,
                 cap=y[pos].norm(dim=1).quantile(0.95))
    if mode == "mean":
        state["mean"] = target[pos].mean(0)
    elif mode == "linear":
        design = torch.cat([c, torch.ones_like(c[:, :1])], -1)
        w = design.T * weights
        sol = torch.linalg.solve(w @ design + 0.01 * torch.eye(design.shape[1]), w @ target)
        state.update(W=sol[:-1], mean=sol[-1])
    else:
        net = architecture(c.shape[1], target.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        batches = torch.Generator().manual_seed(seed + 1)
        for _ in range(epochs):
            indices = torch.multinomial(weights, max(len(rows), 64), replacement=True,
                                        generator=batches)
            for idx in indices.split(64):
                goal = target[idx]
                # Conditional straight path from the factual write to the teacher,
                # expressed in coordinates relative to the factual write.
                t = torch.rand(len(idx), 1) if mode == "flow" else torch.zeros(len(idx), 1)
                inp = torch.cat([c[idx], t * goal, t], 1)
                loss = (net(inp) - goal).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                opt.zero_grad()
                loss.backward()
                opt.step()
        state["net"] = net.state_dict()
        if mode == "flow":
            # Balanced ridge classifier, with the identical train-only representation.
            design = torch.cat([c, torch.ones_like(c[:, :1])], -1)
            w = design.T * weights
            state["gate"] = torch.linalg.solve(
                w @ design + 0.01 * torch.eye(design.shape[1]), w @ (pos.float() * 2 - 1))
    return state


def fit(rows, seed, epochs):
    by = {k: [r for r in rows if r["kind"] == k]
          for k in ("identity", "full_success", "full_failure")}
    ident, wins, fails = by.values()
    info = {k: len(v) for k, v in by.items()}
    info["positive_families"] = len({r["family"] for r in wins + fails})
    info["failure_families"] = len({r["family"] for r in fails})
    if not ident or not (wins or fails):
        return {}, dict(info, status="insufficient_supervision")
    states = {k: train(rows, k, seed, epochs) for k in ("mean", "linear", "mlp", "flow")}
    states["flow_gated"] = dict(states["flow"])
    del states["flow"]["gate"]
    if wins and fails:
        rng = torch.Generator().manual_seed(seed)
        size = min(len(fails), max(1, round(len(wins)*len(fails)/(len(wins)+len(fails)))))
        idx = torch.randperm(len(wins), generator=rng).tolist()[:size]
        use = torch.randperm(len(fails), generator=rng).tolist()[:size]
        subset = wins.copy()
        for j, k in zip(idx, use):
            subset[j] = fails[k]
        info.update(matched_failures=size, matched_positives=len(wins),
                    matched_failure_families=len({fails[k]["family"] for k in use}))
        states["flow_success"] = train(ident + wins, "flow", seed, epochs)
        states["flow_matched"] = train(ident + subset, "flow", seed, epochs)
        for key in ("flow_success", "flow_matched"):
            del states[key]["gate"]
    status = "trained" if info["positive_families"] >= 16 else "low_support"
    return states, dict(info, status=status)


def save(path, obj):
    tmp = Path(path).with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)
