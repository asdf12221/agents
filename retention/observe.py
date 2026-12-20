"""Keep unrestricted calls and standardized next-token decisions separate."""

import json
import re
from contextlib import ExitStack
import torch
from binding_screen import classify, decode
from design import digest
from mechanisms.measure import trace
from pollution_intervene import hook
from .plan import selected


def prepare(tok, row, protocol):
    m, ids, events, pair, task = row
    plain = decode(tok, ids)
    pre = []
    if protocol == "shared":
        text = '<tool_call>\n{"name": "submit", "arguments": {'
        if m["schema"] == "flag":
            text += '"flag": "0", '
        text += '"code": "'
        pre = tok.encode(text, add_special_tokens=False)
        if decode(tok, ids + pre) != plain + text:
            raise ValueError("Rendered bytes changed at assistant boundary")
        plain += text
        for k, t in zip(("gold", "foil"), pair):
            if tok.encode(text + m[k], add_special_tokens=False) != pre + [t]:
                raise ValueError("Need a single contextual candidate token")
    m.update(rendered=digest(plain), fixed=pre)


def invalid_reason(s):
    if "<tool_call>" not in s:
        return "missing_open"
    if "</tool_call>" not in s:
        return "missing_close"
    if s.count("<tool_call>") != 1 or s.count("</tool_call>") != 1:
        return "multiple"
    match = re.fullmatch(r"\s*<tool_call>(.*?)</tool_call>\s*", s, re.S)
    if not match:
        return "outside_text"
    try:
        json.loads(match[1])
    except ValueError:
        return "json"
    return "schema_or_duplicates"


def complete(ctx, task, pre, y):
    tokens = list(pre)
    stop = "limit"
    while len(tokens) < ctx.args.limit:
        t = int(y.argmax())
        if t in ctx.eos:
            stop = f"eos_{t}"
            break
        tokens.append(t)
        if len(tokens) < ctx.args.limit:
            y = ctx.forward([t], ctx.cache.get_seq_length()).logits[0, -1]
    pred = classify(ctx.tok, tokens, task)
    pred.update(
        stop=stop, parse=invalid_reason(pred["text"]) if pred["choice"] == "invalid" else "ok"
    )
    return pred


def score(ctx, y, pair):
    a, b = pair
    t = int(y.argmax())
    logits = y.float()
    return dict(
        margin=float(logits[a] - logits[b]),
        mass=float(logits.softmax(-1)[[a, b]].sum()),
        top=t,
        text_top=decode(ctx.tok, [t]),
        choice="correct" if t == a else "foil" if t == b else "other",
    )


def spans(events):
    return [sorted(events[:2], key=min), sorted(events[2:], key=min)]


def odds(weights, pair):
    a, b = [weights[:, :, -1:, ix].float().sum(-1, keepdim=True) for ix in pair]
    return a.clamp_min(1e-20).log() - b.clamp_min(1e-20).log()


class Observation:
    def __init__(self, ctx, row, p):
        m, ids, events, self.pair, self.task = row
        self.ctx, self.p, self.tail = ctx, p, ids[ctx.cut :]
        self.events = spans(events)
        self.r = r = dict(m, ok=False, pre=[], arms={})
        self.shared = ctx.args.protocol == "shared"
        if self.shared:
            pre = r["fixed"]
        else:
            r.update(complete(ctx, self.task, [], ctx.forward(self.tail).logits[0, -1]))
            if ctx.args.protocol == "legacy" or not r["before"]:
                r["reason"] = "legacy" if ctx.args.protocol == "legacy" else "no_boundary"
                return
            pre = r["tokens"][: r["before"]]
        r["pre"] = self.pre = pre
        self.position()
        self.odds, self.mlp, self.attn = {}, {}, {}
        mids = []
        with ExitStack() as stack:
            for j in range(p + 1, len(ctx.blocks)):
                block = ctx.blocks[j]

                def capture(mod, args):
                    mids.append(args[0][0, -1].clone())

                stack.callback(
                    block.post_attention_layernorm.register_forward_pre_hook(capture).remove
                )
                if selected(m):

                    def save(mod, args, out, j=j):
                        self.attn[j] = out[0].clone()
                        self.odds[j] = [odds(out[1], e) for e in self.events]

                    def mlp(mod, args, out, j=j):
                        self.mlp[j] = out.clone()

                    stack.enter_context(hook(block.self_attn, save))
                    stack.enter_context(hook(block.mlp, mlp))
            out = self.step(output_hidden_states=True, output_attentions=selected(m))
        layer = trace(ctx, out, self.pair)
        self.pivot_state = out.hidden_states[p + 1].clone()
        h = ctx.model.model.norm(torch.stack(mids))
        read = h.float() @ ctx.model.get_output_embeddings().weight[list(self.pair)].float().T
        mid = (read[:, 0] - read[:, 1]).tolist()
        path = [layer[p]]
        if len(mid) != len(layer[p + 1 :]):
            raise ValueError("mid/layer length mismatch")
        for a, b in zip(mid, layer[p + 1 :]):
            path.extend([a, b])
        y = out.logits[0, -1]
        row_score = score(ctx, y, self.pair)
        if not self.shared:
            replay = complete(ctx, self.task, pre, y)
            if (replay["tokens"], replay["stop"], row_score["choice"]) != (
                r["tokens"],
                r["stop"],
                r["choice"],
            ):
                r["reason"] = "replay_or_token_drift"
                return
        r.update(**row_score, trajectory=path, ok=True, reason="ok")

    def position(self):
        ctx = self.ctx
        if self.shared:
            ctx.forward(self.tail + self.pre[:-1])
        else:
            ctx.forward(self.tail)
            for t in self.pre[:-1]:
                ctx.forward([t], ctx.cache.get_seq_length())
        self.cut = ctx.cache.get_seq_length()

    def step(self, **kwargs):
        return self.ctx.forward([self.pre[-1]], self.cut, **kwargs)

    def outcome(self, y):
        r = score(self.ctx, y, self.pair)
        if not self.shared:
            r.update(complete(self.ctx, self.task, self.pre, y))
        return r
