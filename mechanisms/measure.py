"""All state edits are one-position, one-forward hooks at the natural digit."""

import math
from contextlib import ExitStack
import torch
from binding_screen import classify
from design import digest
from discovery_carry import kv
from pollution_intervene import hook, hidden_hook, write_delta
from .design import donor_keys


def trace(ctx, out, pair):
    stack = torch.stack([x[0, -1] for x in out.hidden_states[1:]])
    x = torch.cat((ctx.model.model.norm(stack[:-1]), stack[-1:]))
    head = ctx.model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Need a bias-free head")
    logits = x.float() @ head.weight[list(pair)].float().T
    end = out.logits[0, -1, list(pair)].float()
    if not torch.allclose(logits[-1], end, rtol=0.01, atol=0.02):
        raise ValueError("Final lens mismatch")
    logits[-1] = end
    return (logits[:, 0] - logits[:, 1]).tolist()


def finish(ctx, pre, y, task):
    tokens = pre.copy()
    while len(tokens) < ctx.args.limit:
        digit = int(y.argmax())
        if digit in ctx.eos:
            break
        tokens.append(digit)
        if len(tokens) < ctx.args.limit:
            y = ctx.forward([digit], ctx.cache.get_seq_length()).logits[0, -1]
    return {"tokens": tokens, "choice": classify(ctx.tok, tokens, task)["choice"]}


class Trial:
    def __init__(self, ctx, row, p):
        m, ids, events, pair, task = row
        self.ctx, self.task, self.pair, self.p, self.events = ctx, task, pair, p, events
        tail = ids[ctx.cut :]
        pred = ctx.generate(tail, task)
        self.r = dict(m, **pred, ok=False, reason="unparsed", match=False)
        if ctx.args.part == "track":
            fixed = ctx.forward(tail + ctx.code, output_hidden_states=True)
            self.r["legacy"] = trace(ctx, fixed, pair)
            del fixed
            # Keep prefix choice separate from backend rounding (bulk vs incremental).
            ctx.forward(tail)
            for token in ctx.code[:-1]:
                ctx.forward([token], ctx.cache.get_seq_length())
            fixed = ctx.forward(
                [ctx.code[-1]], ctx.cache.get_seq_length(), output_hidden_states=True
            )
            self.r["fixed"] = trace(ctx, fixed, pair)
            del fixed
        before = pred["before"]
        if not before:
            return
        self.pre = pred["tokens"][:before]
        if pred["tokens"][before] not in pair and pred["choice"] in ("correct", "foil"):
            raise ValueError("Candidate tokenization differs in natural context")
        self.r["match"] = self.pre == ctx.code
        # Follow the original autoregressive token schedule, including the prompt boundary.
        ctx.forward(tail)
        for token in self.pre[:-1]:
            ctx.forward([token], ctx.cache.get_seq_length())
        self.cut = ctx.cache.get_seq_length()
        self.base_attn = {}
        with ExitStack() as stack:
            for j in (p, p + 1):

                def save(mod, args, out, j=j):
                    self.base_attn[j] = out[0].clone()

                stack.enter_context(hook(ctx.blocks[j].self_attn, save))
            self.ref = self.step(
                output_hidden_states=True, output_attentions=ctx.args.part == "joint"
            )
        self.y = self.ref.logits[0, -1].float()
        if finish(ctx, self.pre, self.y, task)["tokens"] != pred["tokens"]:
            self.r["reason"] = "replay_drift"
            return
        self.r.update(ok=True, reason="ok", natural=trace(ctx, self.ref, pair), arms={})
        if ctx.args.part == "track":
            if self.r["match"] and self.r["natural"] != self.r["fixed"]:
                raise ValueError("Identical incremental prefixes gave different margins")
            # Retain selected states on the natural path for an independent readout.
            if ctx.proj is None:
                h = ctx.model.config.hidden_size
                ctx.proj = (
                    torch.randn(h, min(256, h), generator=torch.Generator().manual_seed(421)).to(
                        ctx.device
                    )
                    / h**0.5
                )
            positions = [p - 1, p, p + 1, len(ctx.blocks) - 1]
            selected = torch.stack(
                [self.ref.hidden_states[j + 1][0, -1] for j in positions]
            ).float()
            self.r["projection"] = (
                (torch.nn.functional.normalize(selected, dim=-1) @ ctx.proj).half().tolist()
            )
        self.verify()

    def step(self, **kwargs):
        return self.ctx.forward(self.pre[-1:], self.cut, **kwargs)

    def verify(self):
        if not torch.equal(self.step().logits[0, -1].float(), self.y):
            raise ValueError("Baseline drift after edit")

    def arm(self, name, replace=None, delta=None, block=None, sham=False):
        ctx = self.ctx
        with ExitStack() as stack:
            if replace is not None:
                layer, state = replace
                stack.enter_context(hook(ctx.blocks[layer], hidden_hook(-1, state)))
            if block is not None:

                def clamp(mod, args, out):
                    return (self.base_attn[block], *out[1:])

                stack.enter_context(hook(ctx.blocks[block].self_attn, clamp))
            for j, vec in (delta or {}).items():

                def add(mod, args, out, vec=vec):
                    return (out[0] + vec.to(out[0].dtype), *out[1:])

                stack.enter_context(hook(ctx.blocks[j].self_attn, add))
            y = self.step().logits[0, -1].float()
        if sham and not torch.equal(y, self.y):
            raise ValueError("Sham changed distribution")
        g, f = self.pair
        rec = finish(ctx, self.pre, y, self.task)
        if sham and rec["tokens"] != self.r["tokens"]:
            raise ValueError("Sham changed suffix")
        rec.update(
            shift=float((y[g] - y[f]) - (self.y[g] - self.y[f])),
            kl=float(
                torch.nn.functional.kl_div(y.log_softmax(-1), self.y.softmax(-1), reduction="sum")
            ),
        )
        self.r["arms"][name] = rec

    def bridge(self, index, bank):
        # All donor residuals are sampled after the same generated prefix as the recipient.
        keys = dict(donor_keys(self.r, index))
        self.r["donors"] = {name: index[k]["semantic"] for name, k in keys.items()}
        for j in (self.p - 1, self.p):
            old = self.ref.hidden_states[j + 1][0, -1]
            self.arm(f"{j}/self", replace=(j, old), sham=True)
            for name, idx in keys.items():
                state = bank[idx, tuple(self.pre), j]
                if name == "+++" and not torch.equal(state, old):
                    raise ValueError("Self donor failed incremental reproduction")
                self.arm(f"{j}/{name}", replace=(j, state), sham=name == "+++")
                if j == self.p - 1:
                    # Block just the attention output at the next position in depth.
                    for k in (self.p, self.p + 1):
                        self.arm(f"hold{k}/{name}", replace=(j, state), block=k, sham=name == "+++")
        self.verify()

    def joint(self, doses):
        ctx, p = self.ctx, self.p
        vecs = {}
        norms = {}
        for j in (p, p + 1):
            mod = ctx.blocks[j].self_attn
            _, v = kv(ctx.cache, j)
            for label, spans in (
                ("target", self.events[:2]),
                ("other", self.events[2:]),
                ("random", None),
            ):
                if spans is None:
                    rng = torch.Generator().manual_seed(
                        int(digest((self.r["semantic"], j))[:12], 16)
                    )
                    vec = torch.randn(self.base_attn[j].shape, generator=rng).to(ctx.device)
                else:
                    a, b = [
                        write_delta(mod, self.ref.attentions[j], v, spans, t * math.log(2)).float()
                        for t in (1, -1)
                    ]
                    vec = a - b
                norm = float(vec.norm())
                if not math.isfinite(norm) or norm < 1e-10:
                    self.r.update(ok=False, reason="zero_direction")
                    return
                norms[f"{label}/{j}"] = norm
                vecs[label, j] = vec / norm * self.ref.hidden_states[j][0, -1].float().norm()
        self.r["norms"] = norms
        self.arm(
            "zero", delta={j: torch.zeros_like(vecs["target", j]) for j in (p, p + 1)}, sham=True
        )
        for dose in doses:
            for label in ("target", "other", "random"):
                for sign in (1, -1):
                    self.arm(
                        f"{dose}/{label}/clamp{sign}",
                        delta={p: vecs[label, p] * (sign * dose)},
                        block=p + 1,
                    )
                for a, b in SETTINGS:
                    shifts = {
                        j: vecs[label, j] * (sign * dose)
                        for j, sign in [(p, a), (p + 1, b)]
                        if sign
                    }
                    self.arm(f"{dose}/{label}/{a},{b}", delta=shifts)
        self.verify()


SETTINGS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))


def donor_bank(ctx, blocks, cut, requested, p):
    from .design import key

    bank = {}
    for block in blocks:
        ctx.start(block[0][1], cut)
        for m, ids, *_ in block:
            for pre in requested.get(key(m), ()):
                ctx.forward(ids[cut:])
                for token in pre[:-1]:
                    ctx.forward([token], ctx.cache.get_seq_length())
                out = ctx.forward([pre[-1]], ctx.cache.get_seq_length(), output_hidden_states=True)
                for j in (p - 1, p):
                    bank[key(m), pre, j] = out.hidden_states[j + 1][0, -1].clone()
    return bank
