"""Measure single-turn attention writes and local MLP responses without changing the draft."""

from contextlib import ExitStack
from copy import deepcopy

import torch
import torch.nn.functional as F

from ..d5_gt.mass import SDPA, group_dot, observe
from .stages import checkpoints


def writes(module, q, k, v, steps, mask, spans, scale):
    """Decompose the attention output before bias, using the original full softmax."""
    logits = group_dot(q.index_select(2, steps), k, scale)
    probs = (logits + mask.index_select(2, steps).float())[0].softmax(-1)
    h, n, _ = probs.shape
    values = v[0].repeat_interleave(h // v.size(1), 0).float()
    pieces = []
    for lo, hi in spans:
        if not 0 <= lo < hi <= k.size(2):
            raise ValueError("invalid history span")
        weights = probs[:, :, lo:hi]
        ctx = weights @ values[:, lo:hi]
        pieces.append(ctx.transpose(0, 1).reshape(n, -1))
    projected = F.linear(torch.stack(pieces, dim=1), module.o_proj.weight.float())
    mass = torch.stack(
        [probs[:, :, a:b].sum(-1).mean(0) / (b - a) for a, b in spans], dim=1
    )
    return projected, mass


def _mlp32(block, h):
    # Re-evaluate the two RMSNorm+SwiGLU paths in fp32. BF16 subtraction can
    # otherwise turn very small writes into exact zeros. No parameter mutations.
    norm = block.post_attention_layernorm
    mlp = block.mlp

    def linear(m, x):
        return F.linear(x, m.weight.float(), None if m.bias is None else m.bias.float())

    h = h.float()
    z = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + norm.variance_epsilon)
    z = z * norm.weight.float()
    return linear(
        mlp.down_proj, mlp.act_fn(linear(mlp.gate_proj, z)) * linear(mlp.up_proj, z)
    )


def response(block, h, w, axis, delta, seed):
    """One event at a time, plus half dose and a random direction of equal norm."""
    rng = torch.Generator(device=w.device).manual_seed(seed)
    norm = w.norm(dim=-1, keepdim=True)
    noise = torch.randn(w.shape, device=w.device, generator=rng)
    random = F.normalize(noise, dim=-1) * norm
    base = h[:, None, :]
    perturb = torch.cat([w, w * 0.5, random], 1)
    both = _mlp32(block, torch.cat([base, base - delta * perturb], dim=1))
    changes = (both[:, :1] - both[:, 1:]) / (
        delta * perturb.norm(dim=-1, keepdim=True)
    ).clamp_min(1e-10)
    gains = changes.norm(dim=-1)
    signed = (changes * axis[:, None, :]).sum(-1)
    alignment = F.cosine_similarity(changes, perturb, dim=-1)
    values = torch.stack([torch.log1p(gains), alignment, signed], -1)
    actual, half, control = values.chunk(3, dim=1)
    return actual, half, control


def layers_for(n):
    # Same relative depths across sizes. The latter half is the late window.
    return sorted({round((n - 1) * f) for f in (0.35, 0.5, 0.67, 0.8, 0.92, 1.0)})


@torch.inference_mode()
def capture(draft, turns, stages, layers):
    m = draft.model
    blocks = m.model.layers
    device = draft.last.device
    idx = torch.tensor([x["step"] for x in stages], device=device)
    spans = [(s.start, s.end) for _, s in turns]
    attn = {}
    residual = {}
    total = {}

    def hook(mod, q, k, v, attention_mask, **kw):
        scale = kw.get("scaling") or mod.scaling
        attn[mod.layer_idx] = writes(mod, q, k, v, idx, draft.mask, spans, scale)
        return SDPA(mod, q, k, v, attention_mask, **kw)

    with ExitStack() as stack:
        stack.enter_context(observe([blocks[j] for j in layers], hook))
        for j in layers:

            def post(_mod, args, j=j):
                residual[j] = args[0][0].index_select(0, idx).float()

            def output(_mod, _args, out, j=j):
                total[j] = out[0][0].index_select(0, idx).float()

            stack.enter_context(
                blocks[j].post_attention_layernorm.register_forward_pre_hook(post)
            )
            stack.enter_context(blocks[j].self_attn.register_forward_hook(output))
        hidden = m.model(
            input_ids=draft.act,
            attention_mask=draft.mask,
            past_key_values=deepcopy(draft.base),
            use_cache=True,
        ).last_hidden_state[0]
    # Native SDPA stays active. Drop all stages at and after numerical divergence.
    top = torch.cat(
        [m.lm_head(chunk).topk(2, dim=-1).indices for chunk in hidden.split(32)]
    )
    guessed = top[: len(draft.draft), 0].tolist()
    mismatch = next(
        (j for j, (a, b) in enumerate(zip(guessed, draft.draft)) if a != b), None
    )
    top = top.index_select(0, idx)
    axis = F.normalize(
        m.lm_head.weight[top[:, 0]].float() - m.lm_head.weight[top[:, 1]].float(),
        dim=-1,
    )
    return attn, residual, total, axis, mismatch


@torch.inference_mode()
def trace(draft, prompt, turns, study="both", cap=4, delta=0.1, seed=42):
    """Collect all turns on one native prefix. No annotations or ground-truth action."""
    stages = checkpoints(draft.tok, draft.draft, cap) if turns else []
    if not stages:
        return {"reason": "no_supported_call" if turns else "no_turns", "stages": []}
    model = draft.model
    layers = layers_for(len(model.model.layers))
    attn, residual, total, axis, drift = capture(draft, turns, stages, layers)
    keep = sum(1 for z in stages if drift is None or z["step"] < drift)
    if keep < 2:
        return {"reason": "prefix_mismatch", "mismatch": drift, "stages": []}
    embed = model.get_input_embeddings()
    user = next(
        (
            i
            for i in range(len(prompt.messages) - 1, -1, -1)
            if prompt.messages[i]["role"] == "user"
        ),
        None,
    )
    if user is None:
        return {"reason": "no_request", "stages": []}
    lo, hi = prompt.bounds[user]
    if hi <= lo:
        raise ValueError("empty request")

    def pooled(ids):
        return F.normalize(
            embed(torch.tensor(ids, device=axis.device)).float().mean(0), dim=0
        )

    request = pooled(prompt.tokens[lo:hi])
    # A fixed sketch of the current user and visible prefix. The field name is
    # visible before a value, never supplied externally at a key checkpoint.
    prefix = torch.stack(
        [
            pooled(draft.draft[max(0, s["step"] - 12) : s["step"]])
            if s["step"]
            else request
            for s in stages
        ]
    )
    proj = torch.randn(
        (len(request), 8), generator=torch.Generator().manual_seed(1281)
    ).to(axis.device)
    context = torch.cat(
        [(request @ proj).expand(len(stages), -1), prefix @ proj], dim=1
    )
    features = []
    for j in layers:
        w, mass = attn[j]
        h = residual[j]
        norm = w.norm(dim=-1)
        direct = F.cosine_similarity(w, axis[:, None, :], dim=-1)
        rate = (
            mass
            * torch.tensor(
                [len(prompt.tokens) + s["step"] for s in stages], device=axis.device
            )[:, None]
        )
        reads = torch.stack(
            [
                torch.log(rate.clamp_min(1e-10)),
                torch.log(
                    (
                        norm / total[j].norm(dim=-1, keepdim=True).clamp_min(1e-10)
                    ).clamp_min(1e-10)
                ),
                F.cosine_similarity(w, request, dim=-1),
                F.cosine_similarity(w, prefix[:, None, :], dim=-1),
                F.cosine_similarity(w, total[j][:, None, :], dim=-1),
            ],
            dim=-1,
        )
        vec = [reads, direct.unsqueeze(-1)]
        if study != "inherit":
            vec.extend(response(model.model.layers[j], h, w, axis, delta, seed + j))
        features.append(torch.cat(vec, dim=-1))
    data = torch.stack(features, dim=2)[:keep]
    if not torch.isfinite(data).all() or not torch.isfinite(context).all():
        raise ValueError("nonfinite probe")
    xs = data.cpu().tolist()
    qs = context[:keep].cpu().tolist()
    return dict(
        stages=[dict(s, x=x, q=q) for s, x, q in zip(stages, xs, qs)],
        layers=layers,
        mismatch=drift,
        reason="ok" if drift is None else "partial",
    )
