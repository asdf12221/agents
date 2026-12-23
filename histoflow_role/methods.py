"""Feature views of a shared two-request history. No outcome enters a feature."""
from contextlib import contextmanager
import torch
from action_control.intervene import position
from controlprobe.layout import rephase
from discovery_carry import kv

VARIANTS = {"R": ("R",), "T": ("T", "T_early_mid", "T_mid_late"),
            "CF": ("CF", "CF_switch"), "I": ("I",)}


def factual(e):
    return tuple(e[k + "_null"] + e[k + "_delta"]
                 for k in ("scalar", "dir_s0", "dir_s1"))


def view_event(e, name, other=None):
    if name == "CF":
        return e
    out = {k: e[k] for k in ("event_idx", "rel_start", "rel_len")}
    if name == "I":
        return dict(out, target=(e["response"],))
    x, d0, d1 = factual(e)
    if name == "R":
        return dict(out, target=(x, d0, d1))
    if name == "CF_switch":
        if other["event_idx"] != e["event_idx"]:
            raise ValueError("Switch requires identical history event")
        return dict(out, target=(x, d0, d1), context=factual(other))
    start, end = x.reshape(2, -1)
    if name == "T":
        return dict(out, target=(end, d1), context=(start, d0))
    if name not in ("T_early_mid", "T_mid_late"):
        raise ValueError(name)
    blocks = end.reshape(-1, 5).tensor_split(3)
    if not blocks[-1].numel():
        raise ValueError("Layer transitions require at least three probes")
    j = int(name == "T_mid_late")
    return dict(out, target=(blocks[j+1].flatten(),), context=(blocks[j].flatten(),))


def method_records(records, name):
    for rec in records:
        sides = rec["sides"]
        if name == "CF_switch" and not (rec["prefix_aligned"] and all(sides)):
            yield dict(rec, sides=[None, None], switch_excluded=sum(s is not None for s in sides))
            continue
        result = []
        for i, side in enumerate(sides):
            if side is None:
                result.append(None)
                continue
            other = sides[1-i]["events"] if name == "CF_switch" else [None, None]
            assert len(side["events"]) == len(other)
            events = [view_event(e, name, o) for e, o in zip(side["events"], other)]
            result.append(dict(side, events=events))
        yield dict(rec, sides=result)


@contextmanager
def perturb(ctx, layers, span, channel, step):
    if not span or min(span) < 0 or max(span) >= ctx.cut or len(set(span)) != len(span):
        raise ValueError("Expected unique history token indices")
    saved = []
    try:
        for j in layers:
            tensor = kv(ctx.cache, j)[channel]
            idx = torch.tensor(span, device=tensor.device)
            old = tensor.index_select(-2, idx)
            saved.append((j, idx, old))
            new = rephase(ctx, old, torch.full_like(idx, step)) if channel == 0 else old * (1 + step)
            tensor.index_copy_(-2, idx, new)
        yield
    finally:
        for j, idx, old in saved:
            kv(ctx.cache, j)[channel].index_copy_(-2, idx, old)


def intervention_response(ctx, tail, pre, events, layers):
    """Centered differences of boundary logits. Keep token coordinates fixed across edits."""
    pos = position(ctx, tail, pre)
    base = ctx.forward([pre[-1]], pos).logits[0, -1].float()
    top = base.topk(8).indices
    features = [[] for _ in events]
    try:
        for phase in ("decision", "suffix"):
            for i, span in enumerate(events):
                for channel, h in ((0, 4), (1, .05)):
                    logits = []
                    for step in (h, -h):
                        with perturb(ctx, layers, span, channel, step):
                            if phase == "decision":
                                out = ctx.forward([pre[-1]], pos)
                            else:
                                ctx.forward(tail)
                        if phase == "suffix":
                            for token in pre[:-1]:
                                ctx.forward([token], ctx.cache.get_seq_length())
                            out = ctx.forward([pre[-1]], ctx.cache.get_seq_length())
                        logits.append(out.logits[0, -1].float().clone())
                    delta = (logits[0] - logits[1]) / (2 * h)
                    delta = delta - delta.mean()
                    features[i].extend([delta[top].cpu(), delta.square().mean().sqrt().view(1).cpu()])
    finally:
        ctx.cache.crop(ctx.cut)
    return [torch.cat(f) for f in features]
