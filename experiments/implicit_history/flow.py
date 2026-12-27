"""Clean-only conditional flow matching. No ground-truth fields or failure labels."""

import numpy as np
import torch
from torch import nn

KINDS = ("tool", "key", "value")


def tasks(study):
    a = ["inherit", "static", "shift"] if study != "amplify" else []
    b = ["amplify", "random", "raw_gain"] if study != "inherit" else []
    return a + b


def examples(trace, name):
    """Each item is one transition for all turns in the same history."""
    steps = trace["stages"]
    for j, s in enumerate(steps[1:], 1):
        kind = s["kind"]
        data = np.asarray(s["x"], np.float32)
        n = len(data)
        q = np.broadcast_to(np.r_[np.eye(3)[KINDS.index(kind)], s["q"]], (n, 19))
        if name in ("inherit", "static", "shift"):
            target = data[:, :, :5].reshape(n, -1)
            prev = np.asarray(steps[s["parent"]]["x"], np.float32)[:, :, :5].reshape(
                n, -1
            )
            if name == "static":
                prev = np.zeros_like(prev)
            if name == "shift":
                prev = np.roll(prev, 1, axis=0)
            context = np.concatenate([q, prev], axis=1)
        else:
            # The same direct write and stage condition both MLP distributions.
            context = np.concatenate([q, data[:, :, :6].reshape(n, -1)], axis=1)
            target = data[:, :, 12:15] if name == "random" else data[:, :, 6:9]
            if name == "raw_gain":
                target = target[:, :, 0]
            target = target.reshape(n, -1)
        yield j, kind, target, context.astype(np.float32)


class Flow:
    """Straight Gaussian-to-data paths. Inference energy is not a likelihood."""

    def __init__(self, x, c, seed, epochs):
        self.mu = x.mean(0)
        self.scale = x.std(0, unbiased=False).clamp_min(1e-4)
        self.cm = c.mean(0)
        self.cs = c.std(0, unbiased=False).clamp_min(1e-4)
        x = (x - self.mu) / self.scale
        c = (c - self.cm) / self.cs
        d = x.size(1)
        rng = torch.Generator().manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.net = nn.Sequential(
                nn.Linear(d + c.size(1) + 1, 96),
                nn.SiLU(),
                nn.Linear(96, 96),
                nn.SiLU(),
                nn.Linear(96, d),
            )
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.002)
        for _ in range(epochs):
            for ix in torch.randperm(len(x), generator=rng).split(256):
                y = x[ix]
                e = torch.randn(y.shape, generator=rng)
                t = torch.rand((len(y), 1), generator=rng)
                pred = self.net(torch.cat([(1 - t) * e + t * y, c[ix], t], dim=1))
                loss = (pred - (y - e)).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.net.eval()
        # Common random numbers across all stages and all candidate turns.
        samples = torch.randn((2, d), generator=rng)
        self.noise = torch.cat([samples, -samples], dim=0).repeat(4, 1)
        self.t = torch.tensor([0.2, 0.4, 0.6, 0.8]).repeat_interleave(4)[:, None]

    @torch.no_grad()
    def score(self, x, c):
        x = ((torch.as_tensor(x) - self.mu) / self.scale)[:, None, :]
        c = ((torch.as_tensor(c) - self.cm) / self.cs)[:, None, :]
        y = (1 - self.t) * self.noise + self.t * x
        v = self.net(
            torch.cat(
                [y, c.expand(-1, len(self.t), -1), self.t.expand(len(y), -1, -1)], dim=2
            )
        )
        return (v - (x - self.noise)).square().mean((1, 2)).numpy()


class Scorer:
    def __init__(self, fit, cal, study, seed, epochs):
        self.models = {}
        self.refs = {}
        self.support = {}
        self.names = tasks(study)
        for name in self.names:
            flat = [ex for z in fit for ex in examples(z, name)]
            if not flat:
                raise ValueError("no supported clean draft in fit, inspect traces")
            if name == "shift":
                self.models[name] = self.models["inherit"]
            elif name != "raw_gain":
                x, c = [
                    torch.from_numpy(np.concatenate([e[k] for e in flat]))
                    for k in (2, 3)
                ]
                self.models[name] = Flow(x, c, seed, epochs)
            by_kind = {kind: [] for kind in KINDS}
            for z in cal:
                for _, kind, energy in self.raw(z, name):
                    by_kind[kind].extend(energy)
            self.refs[name] = {}
            self.support[name] = {}
            for kind, vals in by_kind.items():

                def histories(rows):
                    return sum(
                        any(s["kind"] == kind for s in r["stages"]) for r in rows
                    )

                n, m = histories(fit), histories(cal)
                self.support[name][kind] = dict(
                    fit_histories=n, cal_histories=m, cal_turn_steps=len(vals)
                )
                if n < 2 or m < 2:
                    continue
                q1, med, q3 = np.percentile(vals, [25, 50, 75])
                self.refs[name][kind] = (float(med), max(0.00001, float(q3 - q1)))
            if not self.refs[name]:
                raise ValueError("insufficient clean stage support in fit/cal")

    def raw(self, z, name):
        for j, kind, x, c in examples(z, name):
            energy = x.mean(1) if name == "raw_gain" else self.models[name].score(x, c)
            if not np.isfinite(energy).all():
                raise ValueError("nonfinite score")
            yield j, kind, energy

    def score(self, trace):
        out = {}
        for name in self.names:
            steps = []
            for j, kind, e in self.raw(trace, name):
                if kind not in self.refs[name]:
                    continue
                med, iqr = self.refs[name][kind]
                steps.append(
                    dict(
                        stage=j,
                        kind=kind,
                        energy=e.tolist(),
                        z=((e - med) / iqr).tolist(),
                    )
                )
            if not steps:
                continue
            vals = np.array([s["z"] for s in steps])
            out[name] = dict(
                steps=steps,
                score=vals.max(0).tolist(),
                peak_stage=[steps[i]["stage"] for i in vals.argmax(0)],
            )
        return out
