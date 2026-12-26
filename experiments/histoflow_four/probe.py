"""One-decision white-box measurements for Qwen3, Llama and Gemma2 (Transformers 4.53.3)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from .data import canonical, context


class Unusable(ValueError):
    """Known input-side exclusion. Forward or model errors must propagate."""


@dataclass
class Input:
    ids: torch.Tensor
    events: torch.Tensor          # [events, tokens], excludes the request
    alt_ids: torch.Tensor | None
    alternate: str


def render(tok, p, device, max_length, counterfactual=True, digits=False):
    """Single chat turn with an explicit transcript, identical across tool template versions."""
    if not p["history"]:
        raise Unusable("empty_history")
    header = "Read the following transcript and answer the final request.\n"
    header += "".join(x + "\n" for x in p["system"])
    if p["tools"]:
        header += "Available tools: " + canonical(p["tools"]) + "\n"
    lines = [canonical([r, name, body]) for r, name, body in p["history"]]
    body = header + "\n".join(lines) + "\nFinal request:\n"
    request = p["request"]
    if not request:
        raise Unusable("empty_request")
    user = body + request
    if tok.chat_template:
        text = tok.apply_chat_template([dict(role="user", content=user)], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    else:
        text = (tok.bos_token or "") + user + "\nAnswer:\n"
    if digits:
        text += "Code="
    if text.count(user) != 1:
        raise ValueError("Chat template altered the transcript, cannot align events safely")
    offset = text.index(user)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids = torch.tensor(enc["input_ids"], device=device).view(1, -1)
    if ids.size(1) > max_length:
        raise Unusable("over_length")
    lo, hi = np.array(enc["offset_mapping"]).T

    def span(a, b):
        return (hi > a) & (lo < b) & (hi > lo)

    pos = offset + len(header)
    masks = []
    for line in lines:
        masks.append(span(pos, pos + len(line)))
        pos += len(line) + 1
    masks = np.stack(masks)
    start = offset + len(body)
    query = span(start, start + len(request))
    if (masks.sum(0) > 1).any() or not masks.any(1).all() or masks[:, -1].any():
        raise ValueError("Overlapping, empty or misaligned event spans")
    if not query.any() or (masks & query).any():
        raise ValueError("Request and history were not separated")
    alt_ids, mode = None, "none"
    if counterfactual:
        alt_ids = ids.clone()
        if p["alternate"] is not None:
            other = text[:start] + p["alternate"] + text[start + len(request):]
            alt_ids = torch.tensor(tok.encode(other, add_special_tokens=False), device=device)[None]
            if alt_ids.shape != ids.shape or not torch.equal(alt_ids[:, ~query], ids[:, ~query]):
                raise ValueError("alternate_request must preserve token length and all non-request IDs")
            mode = "swap"
        else:
            qmark = tok.encode("?", add_special_tokens=False)
            if len(qmark) != 1:
                raise ValueError("Expected a single question-mark token")
            alt_ids[:, query] = qmark[0]
            mode = "neutral"
        if torch.equal(alt_ids, ids):
            raise ValueError("Counterfactual request is identical")
    return Input(ids, torch.as_tensor(masks, device=device), alt_ids, mode)


def fork_cache(cache, count):
    """Share the prefix read-only. DynamicCache.update appends into independent lists."""
    return DynamicCache.from_legacy_cache(tuple(
        (k.expand(count, -1, -1, -1), v.expand(count, -1, -1, -1)) for k, v in cache
    ))


def writes(attn, values, weights, masks):
    """Exact grouped-query decomposition before any post-attention normalization."""
    nheads, seq = weights.shape
    kv_heads = values.shape[0]
    if seq != masks.size(1) or values.size(1) != seq or nheads % kv_heads:
        raise ValueError("Cannot align event spans and attention cache")
    # Avoid replicating values [kv_heads, seq, dim] for every query head.
    grouped = weights.float().view(kv_heads, -1, seq)
    a = masks.float()[:, None, None, :] * grouped.unsqueeze(0)
    parts = torch.einsum("ekgs,ksd->ekgd", a, values.float()).flatten(1)
    # The module's bias is shared and cannot be attributed to any message.
    projected = F.linear(parts.to(attn.o_proj.weight.dtype), attn.o_proj.weight).float()
    return projected, a.sum(-1).flatten(1)


def lognorm(x):
    return x.float().norm(dim=-1).clamp_min(1e-10).log()


def stack_state(w, heads, mask, mlp, residual):
    mass = heads.mean(1).clamp_min(1e-12)
    return torch.stack((
        mass.log(),
        (mass * mask.size(1) / mask.sum(1)).log(),
        (heads.amax(1) / mass).log1p(),
        lognorm(w),
        lognorm(w) - lognorm(residual),
        F.cosine_similarity(w, mlp.float(), dim=-1),
        F.cosine_similarity(w, residual.float(), dim=-1),
    ), dim=1)


@contextmanager
def capture_mlp(layers, indices):
    saved, handles = {}, []
    try:
        for i in indices:
            def save(_module, _inputs, out, layer=i):
                saved[layer] = out[:, -1].float()
            handles.append(layers[i].mlp.register_forward_hook(save))
        yield saved
    finally:
        for h in handles:
            h.remove()


class Probe:
    def __init__(self, model, tok, *, max_length=16384, delta=.25, chunk=2, layers=None, prefill=512):
        self.model, self.tok = model.eval(), tok
        self.blocks = model.model.layers
        n = len(self.blocks)
        self.layers = tuple(layers or np.rint(np.linspace(max(0, min(n - 4, n // 4)), n - 1, 4)).astype(int).tolist())
        if len(self.layers) != 4 or sorted(set(self.layers)) != list(self.layers) or not 0 <= self.layers[0] < self.layers[-1] < n:
            raise ValueError("Need four increasing zero-based layer indices")
        self.pivot = self.layers[1]
        self.device = model.get_input_embeddings().weight.device
        self.max_length = min(max_length, model.config.max_position_embeddings)
        if not 0 < delta <= 1 or chunk < 1 or prefill < 1:
            raise ValueError("Require 0 < delta <= 1 and chunk >= 1")
        self.delta, self.chunk = delta, chunk
        self.prefill = prefill

    def logits(self, hidden):
        logits = self.model.lm_head(hidden).float()
        cap = getattr(self.model.config, "final_logit_softcapping", None)
        return logits if not cap else cap * (logits / cap).tanh()

    def replay(self, ids, prefix, offsets=None):
        """Alter only the last query's pivot write. Re-evaluate its MLP and entire suffix."""
        count = 1 if offsets is None else len(offsets)
        head = self.blocks[self.pivot].self_attn.o_proj
        hook = None
        if offsets is not None:
            def edit(_model, _inputs, output):
                return (output.float() - offsets[:, None, :]).to(output.dtype)
            hook = head.register_forward_hook(edit)
        try:
            with capture_mlp(self.blocks, self.layers) as mlp:
                out = self.model.model(input_ids=ids[:, -1:].expand(count, 1),
                                       past_key_values=fork_cache(prefix, count), use_cache=True,
                                       output_attentions=offsets is None, output_hidden_states=offsets is None,
                                       return_dict=True)
        finally:
            if hook is not None:
                hook.remove()
        return out, mlp

    def response(self, ids, prefix, w, last, mlp):
        """Seven finite differences. All readout directions are defined by the unedited model."""
        lp = self.logits(last).log_softmax(-1)
        top, second = lp[0].topk(2).indices
        original_entropy = -(lp.exp() * lp).sum(-1)
        rows = []
        for part in w.split(self.chunk):
            out, ms = self.replay(ids, prefix, self.delta * part)
            changed = out.last_hidden_state[:, -1]
            lq = self.logits(changed).log_softmax(-1)
            d = self.delta
            hd = (last.float() - changed.float()) / d
            md = (mlp - ms[self.pivot]) / d
            dp = (lp - lq) / d
            rows.append(torch.stack((
                lognorm(hd), lognorm(md), lognorm(md) - lognorm(part),
                dp[:, top], dp[:, top] - dp[:, second],
                (original_entropy + (lq.exp() * lq).sum(-1)) / d,
                (lp.exp() * dp).sum(-1).clamp_min(0) / d,
            ), dim=1))
            del out
        return torch.cat(rows)

    @torch.inference_mode()
    def observe(self, ids, masks, perturb):
        prefix = None
        for part in ids[:, :-1].split(self.prefill, dim=1):
            prefix = self.model.model(input_ids=part, past_key_values=prefix, use_cache=True,
                                      return_dict=True).past_key_values
        out, mlp = self.replay(ids, prefix)
        stages, pivot_write = [], None
        for layer in self.layers:
            weights = out.attentions[layer][0, :, -1]
            vals = out.past_key_values[layer][1][0]
            w, heads = writes(self.blocks[layer].self_attn, vals, weights, masks)
            stages.append(stack_state(w, heads, masks, mlp[layer], out.hidden_states[layer][:, -1]))
            if layer == self.pivot:
                pivot_write = w
        last = out.last_hidden_state[:, -1]
        del out
        resp = self.response(ids, prefix, pivot_write, last, mlp[self.pivot]) if perturb else None
        return torch.stack(stages, dim=1), resp, last

    @torch.inference_mode()
    def audit(self, x, last):
        """Independent all-layer masking for the controlled ten-digit readout, never a detector feature."""
        codes = [self.tok.encode(str(i), add_special_tokens=False) for i in range(10)]
        if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != 10:
            raise ValueError("Digit audit requires ten distinct single-token digits")
        idx = [c[0] for c in codes]
        def score(hidden):
            return self.logits(hidden)[0, idx].cpu().tolist()
        removed = []
        for mask in x.events:
            # Keep index positions and all other keys fixed. Recompute prefill from scratch.
            result = self.model.model(input_ids=x.ids, attention_mask=(~mask)[None].long(),
                                      use_cache=False, return_dict=True)
            removed.append(score(result.last_hidden_state[:, -1]))
        return {"base": score(last), "removed": removed}

    def extract(self, prompt, arms, digits=False, *, audit=True):
        x = render(self.tok, prompt, self.device, self.max_length, "binding" in arms, digits)
        state, response, last = self.observe(x.ids, x.events, "response" in arms)
        ctx, peers = context(prompt, x.events.sum(1).tolist())
        rec = dict(state=state.cpu().tolist(), context=ctx, peers=peers,
                   tokens=x.ids.shape[1], alternate=x.alternate)
        if x.alt_ids is not None:
            alt = self.observe(x.alt_ids, x.events, False)[0]
            rec["change"] = (state - alt).cpu().tolist()
        if response is not None:
            rec["response"] = response.cpu().tolist()
        if digits and audit:
            rec["audit"] = self.audit(x, last)
        return rec
