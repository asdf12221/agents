"""Paired inputs, frozen-model measurements, and localized attention edits."""

import copy
import json
import math

import torch
from binding_screen import classify
from design import digest
from discovery_carry import kv
from explorations.design_pairs import batch
from pollution_design import encode
from pollution_intervene import hook, write_delta


def inputs(tok, cfg, i):
    grid = batch(tok, "layout", cfg.seed, i, cfg.gap, cfg.style)
    # Keep both orders, layouts, depths and requests in every intervention task.
    if cfg.part == "edit":
        return [r for r in grid if r[0]["alt"] == i // 2 % 2 and r[0]["v"] == (1, -1)[i // 4 % 2]]
    index = {
        (m["d"], m["q"], m["v"], m["o"], m["slot"], m["alt"]): row for row in grid for m in [row[0]]
    }
    extra = []
    for (d, q, v, o, s, a), row in index.items():
        if d != 3:
            continue
        m, ids, events, pair, task = row
        twin = index[d, -q, v, o, s, a]
        # Keep twin selector and all history tokens, invert the two terminal edges.
        task = copy.deepcopy(task)
        text = twin[-1]["messages"][-1]["content"]
        intro, rest = text.split(": ", 1)
        table, end = rest.split(". Follow the selector", 1)
        edges = {k: {"A": "B", "B": "A"}.get(val, val) for k, val in json.loads(table).items()}
        at = end.split("Selector: ")[1].split(".")[0]
        for _ in range(3):
            at = edges[at]
        task["messages"][-1]["content"] = (
            intro + ": " + json.dumps(edges) + ". Follow the selector" + end
        )
        changed, spans = encode(tok, task, cfg.style)
        delta = [(x, y) for x, y in zip(twin[1], changed) if x != y]
        if (
            at != m["source"]
            or len(changed) != len(ids)
            or events != spans
            or len(delta) != 2
            or delta[0] != delta[1][::-1]
            or m["history"] != twin[0]["history"]
        ):
            raise ValueError("Invalid terminal-edge intervention")
        extra.append(
            (dict(m, cue="rewire", prompt_sha=digest(changed)), changed, spans, pair, task)
        )
    return grid + extra


def measure(ctx, row):
    m, ids, _, (g, f), task = row
    tail = ids[ctx.cut :]
    pred = ctx.generate(tail, task)
    out = ctx.forward(tail + ctx.code, output_hidden_states=True)
    x = torch.stack([a[0, -1] for a in out.hidden_states[1:]])
    # HF's last hidden state already includes the final RMSNorm.
    z = torch.cat((ctx.model.model.norm(x[:-1]), x[-1:]))
    head = ctx.model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("This lens assumes a bias-free head")
    scores = z.float() @ head.weight[[g, f]].float().T
    margin = scores[:, 0] - scores[:, 1]
    end = out.logits[0, -1, [g, f]].float()
    # BF16 rounding in the native head matters at ties.
    error = float((scores[-1] - end).abs().max())
    if error > 0.02 + 0.01 * float(end.abs().max()):
        raise ValueError("Final lens mismatch")
    margin[-1] = end[0] - end[1]
    h = torch.nn.functional.normalize(x.float(), dim=-1)
    projected = (h @ ctx.proj).cpu().numpy()
    return dict(
        m,
        **pred,
        margin=margin.tolist(),
        lens_error=error,
        prefix_match=pred["tokens"][: len(ctx.code)] == ctx.code,
    ), projected


def edit(ctx, row, layers, dose):
    """Intervene at the prediction of the digit, and continue from edited KV."""
    m, ids, events, (g, f), task = row
    tail = ids[ctx.cut :]
    pred = ctx.generate(tail, task)
    before = pred["before"]
    # For outputs with no recoverable digit, measure a separate fixed-prefix diagnostic.
    pre = ctx.code if before is None else pred["tokens"][:before]
    seq = tail + pre
    ctx.forward(seq[:-1])
    cut = ctx.cache.get_seq_length()

    def step(detail=False):
        return ctx.forward(seq[-1:], cut, output_attentions=detail, output_hidden_states=detail)

    def complete(y):
        tokens = pre.copy()
        while len(tokens) < ctx.args.limit:
            token = int(y.argmax())
            if token in ctx.eos:
                break
            tokens.append(token)
            if len(tokens) < ctx.args.limit:
                y = ctx.forward([token], ctx.cache.get_seq_length()).logits[0, -1]
        return tokens

    ref = step(True)
    y = ref.logits[0, -1].float()
    eligible = before is not None and complete(y) == pred["tokens"]
    base = float(y[g] - y[f])
    result = dict(
        m,
        **pred,
        eligible=eligible,
        replay_mismatch=before is not None and not eligible,
        base=base,
        edits={},
    )
    for layer in layers:
        mod = ctx.blocks[layer].self_attn
        _, values = kv(ctx.cache, layer)
        scale = ref.hidden_states[layer][0, -1].float().norm()
        seed = int(digest((ctx.args.seed, m["family"], m["history"], m["item"], layer))[:12], 16)
        rng = torch.Generator().manual_seed(seed)
        rand = torch.randn((1, 1, ref.hidden_states[0].shape[-1]), generator=rng)
        directions = {"random": rand.to(y.device)}
        for name, spans in (("target", events[:2]), ("other", events[2:])):
            shifts = [
                write_delta(mod, ref.attentions[layer], values, spans, sign * math.log(2))
                for sign in (1, -1)
            ]
            directions[name] = shifts[0].float() - shifts[1].float()

        def intervention(delta):
            def apply(_module, _args, out):
                return (out[0] + delta.to(out[0].dtype), *out[1:])

            with hook(mod, apply):
                return step().logits[0, -1].float()

        if not torch.equal(intervention(torch.zeros_like(directions["target"])), y):
            raise ValueError("Sham changed logits")
        for name, vec in directions.items():
            norm = float(vec.norm())
            active = math.isfinite(norm) and norm > 1e-10
            unit = vec / norm if active else torch.zeros_like(vec)
            for sign in (1, -1):
                change = unit * (scale * sign * dose)
                logits = intervention(change)
                margin = float(logits[g] - logits[f])
                rec = dict(
                    margin=margin,
                    norm=norm,
                    active=active,
                    delta_norm=float(change.norm()),
                    top=int(logits.argmax()),
                    kl=float(
                        torch.nn.functional.kl_div(
                            logits.log_softmax(-1), y.softmax(-1), reduction="sum"
                        )
                    ),
                )
                if eligible:
                    tokens = complete(logits)
                    rec.update(tokens=tokens, choice=classify(ctx.tok, tokens, task)["choice"])
                result["edits"][f"{layer}/{name}/{sign}"] = rec
        if not torch.equal(step().logits[0, -1].float(), y):
            raise ValueError("Cache restoration failed")
    return result
