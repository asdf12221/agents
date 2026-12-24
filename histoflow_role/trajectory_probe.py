"""Causal-prefix checkpoints and event-specific local residual probes."""
from contextlib import ExitStack
import re
import torch
import torch.nn.functional as F

from .trajectory_data import outcome
from .features import _extract_pass_writes, _scalar_stats_for_pass
from binding_screen import decode, greedy

STAGES = ("history", "request", "tool", "field", "value")


def boundaries(tok, tokens, field):
    """Use only prefix matches. Never accept a merged token containing any value."""
    stops = []
    patterns = [r'"name"\s*:\s*"[^"]+$',
                r'"arguments"\s*:\s*\{.*?"'+re.escape(field)+r'$',
                r'"'+re.escape(field)+r'"\s*:\s*"$']
    # Tool name can consist of multiple tokens. Record end just before closing quote.
    text = decode(tok, tokens)
    tool = re.search(r'"name"\s*:\s*"([^"]+)"', text)
    if not tool:
        return None
    for i in range(1, len(tokens)+1):
        prefix = decode(tok, tokens[:i])
        if not text.startswith(prefix):
            continue
        if not stops and len(prefix) != tool.end(1):
            continue
        if re.search(patterns[len(stops)], prefix, re.S):
            stops.append(i)
            if len(stops) == 3:
                return stops
    return None


def direction(ctx, case, prefix):
    """Evaluation directions only. Reject ambiguous/non-single-token continuations."""
    values = case["meta"]["values"]
    base = decode(ctx.tok, prefix)
    if len(set(values)) != len(values):
        return None
    ids = []
    for value in values:
        tok = ctx.tok.encode(value, add_special_tokens=False)
        if len(tok) != 1 or decode(ctx.tok, prefix+tok) != base+value:
            return None
        ids.append(tok[0])
    return ids


def local_response(block, h, writes, delta, readout=None):
    """All perturbations are independent re-evaluations of the same local MLP."""
    w = torch.stack(writes).to(h.device).float()
    h = h.float().reshape(1, -1)
    batch = torch.cat([h, h-delta*w]).to(block.mlp.down_proj.weight.dtype)
    out = block.mlp(block.post_attention_layernorm(batch)).float()
    diff = out[:1]-out[1:]
    norm = delta*w.norm(dim=1)
    gain = diff.norm(dim=1)/(norm+1e-8)
    # No label-dependent projection enters the learned representation.
    effect = None if readout is None else (diff @ readout.float().T / delta).cpu()
    return gain.cpu(), effect, (batch[1:] == batch[:1]).all(dim=1).cpu()


def _stage_logit_stats(logits):
    """Label-free observable top-2 logit margin and entropy at a stage checkpoint."""
    z = logits.detach().float().view(-1)
    top2 = torch.topk(z, k=min(2, z.numel())).values
    margin = float(top2[0] - top2[1]) if top2.numel() > 1 else 0.0
    log_p = F.log_softmax(z, dim=-1)
    entropy = float(-(log_p.exp() * log_p).sum().clamp_min(0.0))
    return dict(top2_margin=margin, entropy=entropy)


def observe(ctx, case, start, end, ids, layers, delta, readout, return_stage_stats=False):
    residual = {}
    stage_logits = {}
    spans = case["spans"]
    def _run():
        y = ctx.forward(ids[start:end], start, output_attentions=True).logits[0, -1]
        stage_logits["y"] = y.detach()
        return y
    with ExitStack() as stack:
        for j in layers:
            def capture(mod, args, j=j):
                residual[j] = args[0][0, -1].detach().clone()
            stack.enter_context(ctx.blocks[j].post_attention_layernorm.register_forward_pre_hook(capture))
        data = _extract_pass_writes(ctx, layers, spans, _run)
    scalar, dirs = _scalar_stats_for_pass(data, layers, spans)
    features = [dict(s=torch.tensor(s), d=F.normalize(torch.stack(d).mean(0), dim=0))
                for s,d in zip(scalar, dirs)]
    diagnostics = []
    for j in layers:
        w = [data["writes"][i][j] for i in range(len(spans))]
        gain, effect, rounded = local_response(ctx.blocks[j], residual[j], w, delta, readout)
        diagnostics.append(dict(layer=j, gain=gain.tolist(), rounded=rounded.tolist(),
                                signed=effect.tolist() if effect is not None else None))
    if return_stage_stats:
        return features, diagnostics, _stage_logit_stats(stage_logits["y"])
    return features, diagnostics


@torch.inference_mode()
def collect(ctx, case, layers, delta, limit, chunk):
    ids = case["ids"]
    tokens = greedy(ctx.model, ids, limit, ctx.eos, chunk)
    text = decode(ctx.tok, tokens)
    status, selected = outcome(text, case)
    row = dict(meta=case["meta"], field=case["field"], choice=status, selected=selected,
               output=text, stops=None)
    steps = boundaries(ctx.tok, tokens, case["field"])
    if steps is None:
        return row
    stops = [case["history"], len(ids)] + [len(ids)+x for x in steps]
    prefix = tokens[:steps[-1]]
    candidates = direction(ctx, case, prefix)
    row.update(stops=stops, prefix=prefix, candidates=candidates, states=[], mlp=[], stage_stats=[])
    # Frozen text embeddings only. No generated value or reference label.
    emb = ctx.model.get_input_embeddings()
    query = torch.tensor(ids[case["history"]:], device=emb.weight.device)
    row["request"] = F.normalize(emb(query).float().mean(0),dim=0).cpu()
    readout = ctx.model.lm_head.weight[candidates] if candidates else None
    full = ids + prefix
    start = stops[0]-1
    ctx.start(full, start)
    for end in stops:
        features, diag, st_stat = observe(
            ctx, case, start, end, full, layers, delta, readout, return_stage_stats=True)
        row["states"].append(features)
        row["mlp"].append(diag)
        row["stage_stats"].append(st_stat)
        start = end
    return row


@torch.inference_mode()
def verify(ctx, case, row, event, stage, layer, delta):
    """Replay a stage with its event write reduced; hold generated tokens fixed."""
    ids = case["ids"] + row["prefix"]
    stop = row["stops"][stage]
    block = ctx.blocks[layer]
    span = case["spans"][event]
    ctx.start(ids, stop-1)
    from .features import direct_event_write
    from discovery_carry import kv
    def replay(kind):
        def edit(mod, args, out):
            w, _ = direct_event_write(mod, out[1], kv(ctx.cache, layer)[1], span)
            if kind == "sham":
                # Same norm, permuted hidden dimensions.
                w = w.roll(max(1, len(w)//2))
            z = out[0].clone()
            z[0, -1] -= (delta*w).to(z)
            return (z, *out[1:])
        with ExitStack() as stack:
            if kind != "base":
                stack.enter_context(block.self_attn.register_forward_hook(edit))
            out = ctx.forward([ids[stop-1]], stop-1, output_attentions=True)
        if stop < len(ids):
            out = ctx.forward(ids[stop:], stop)
        return out.logits[0,-1,row["candidates"]].float().cpu().tolist()
    return {k: replay(k) for k in ("base","attenuate","sham")}


@torch.inference_mode()
def measure_event_harm(ctx, case, row, event, stage, layers, delta):
    """Direction 4: Attenuate event i's attention write across `layers` and measure causal harm H_i.

    Works on BOTH Conflict (distinct candidates) and Clean (identical values) because it
    computes full-vocab label-free impact (margin_drop, p_top1_drop, kl_shift) alongside
    gold-anchored H_i = D_att - D_orig (0.0 on Clean). Always pairs with dimension-roll sham.
    """
    from .features import direct_event_write
    from .harm_flow import compute_causal_harm
    from discovery_carry import kv

    ids = case["ids"] + row["prefix"]
    stop = row["stops"][stage]
    span = case["spans"][event]
    target_layers = [layers] if isinstance(layers, int) else list(layers)
    ctx.start(ids, stop - 1)

    def replay(kind):
        with ExitStack() as stack:
            if kind != "base":
                for layer in target_layers:
                    block = ctx.blocks[layer]
                    def edit(mod, args, out, layer=layer):
                        w, _ = direct_event_write(mod, out[1], kv(ctx.cache, layer)[1], span)
                        if kind == "sham":
                            w = w.roll(max(1, len(w) // 2))
                        z = out[0].clone()
                        z[0, -1] -= (delta * w).to(z)
                        return (z, *out[1:])
                    stack.enter_context(block.self_attn.register_forward_hook(edit))
            out = ctx.forward([ids[stop - 1]], stop - 1, output_attentions=True)
        if stop < len(ids):
            out = ctx.forward(ids[stop:], stop)
        return out.logits[0, -1].float().cpu()

    y_base = replay("base")
    y_att = replay("attenuate")
    y_sham = replay("sham")
    cands = row.get("candidates")
    tgt = case["meta"].get("target")
    return {
        "attenuate": compute_causal_harm(y_base, y_att, candidates=cands, target_idx=tgt),
        "sham": compute_causal_harm(y_base, y_sham, candidates=cands, target_idx=tgt),
    }
