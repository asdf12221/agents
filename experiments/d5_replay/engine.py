"""Label-blind D3 selection and intervention. Only the driver can access gold or paired views."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from .cache import ARMS, Span, age_plans, check_spans, prepare
from .legacy import (LowRankBilinearListwiseGate, build_atomic_tool_turns, collect_eos_ids,
                     compute_message_token_spans, score_units_d3)
from .qk import actual_mass, capture_queries, choose, partitions


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


class Detector:
    """Frozen v4 CALL probe and v7 D3 gate, as used in the v10-aligned evaluation."""

    def __init__(self, bundle, ckpt):
        gate = torch.load(bundle, map_location="cpu", weights_only=True)
        raw = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.decision = int(gate.get("decision_layer", gate.get("dec_layer")))
        self.weight = gate["decision_weight"].float()
        self.bias = float(gate["decision_bias"])
        self.layers = [int(i) for i in raw["rcpt_layers"]]
        self.rank = LowRankBilinearListwiseGate(raw["d_model"], len(self.layers), raw["rank"])
        self.rank.load_state_dict(raw["full_state"])
        self.rank.eval()

    def select(self, messages, spans, length, prefix_h, query_h, threshold, call_threshold):
        h = F.normalize(query_h[self.decision][-1], dim=-1)
        p_call = (h @ self.weight + self.bias).sigmoid().item()
        units = score_units_d3(messages, spans, length, [prefix_h[i] for i in self.layers],
                               self.rank, build_atomic_tool_turns,
                               hq_list=[query_h[i][-1] for i in self.layers])
        if not all(math.isfinite(p) for p in [p_call] + [p for _, p in units]):
            raise ValueError("non-finite detector scores")
        selected = [Span(s, e, p) for (s, e), p in units if p >= threshold and p_call >= call_threshold]
        check_spans(selected, length)
        return p_call, selected


@contextmanager
def probe_states(layers, indices):
    states, handles = {}, []

    def collect(idx):
        def hook(module, args):
            states[idx] = args[0][0].detach().to(device="cpu", dtype=torch.float32)
        return hook

    try:
        for i in set(indices):
            handles.append(layers[i].post_attention_layernorm.register_forward_pre_hook(collect(i)))
        yield states
    finally:
        for h in handles:
            h.remove()


class Engine:
    def __init__(self, model, tok, detector, config):
        self.model, self.tok, self.detector, self.cfg = model, tok, detector, config
        cfg = model.config
        if cfg.model_type not in ("qwen3", "llama") or getattr(cfg, "sliding_window", None):
            raise ValueError("Only dense full-attention Qwen3 and Llama-family models are supported")
        self.layers = model.model.layers
        if (not detector.layers or any(i < 0 or i >= len(self.layers)
                                      for i in detector.layers + [detector.decision])
                or detector.weight.numel() != cfg.hidden_size
                or detector.rank.d_in != cfg.hidden_size * len(detector.layers)):
            raise ValueError("frozen gates do not match the model's layers or hidden size")
        self.first = int(len(self.layers) * config.start_layer_frac)
        self.theta = float(cfg.rope_theta)
        self.eos = collect_eos_ids(tok)

    def observe(self, prefix, last, messages, boundaries):
        model, det, cfg = self.model, self.detector, self.cfg
        start = clock(prefix.device)
        with probe_states(self.layers, det.layers) as pre:
            base = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        # D3's query and the QK policy see the same final prompt token. This
        # provisional call uses a clone so generation still consumes it once.
        with probe_states(self.layers, det.layers + [det.decision]) as hq, \
                capture_queries(self.layers, self.first) as queries:
            live = model(input_ids=last, past_key_values=deepcopy(base),
                         use_cache=True, logits_to_keep=1).past_key_values
        p_call, spans = det.select(messages, boundaries, prefix.size(1), pre, hq,
                                   cfg.threshold, cfg.call_threshold)
        search = clock(prefix.device)
        details = []
        if spans:
            bg, events = partitions(queries, live, spans, cfg.grid, self.theta)
            details = choose(bg, events, cfg.grid, cfg.tau, cfg.floor)
        info = dict(p_call=p_call, spans=[dict(**s._asdict(), **d) for s, d in zip(spans, details)],
                    prefix_tokens=prefix.size(1), prefill_probe_ms=(search - start) * 1000,
                    search_ms=(clock(prefix.device) - search) * 1000)
        return base, spans, info

    def generate(self, cache, last, spans):
        pieces, observed = [], []
        current = last
        stopped = False
        for step in range(self.cfg.max_new_tokens):
            measure = step == 0 and bool(spans)
            with (capture_queries(self.layers, self.first) if measure else nullcontext()) as queries:
                out = self.model(input_ids=current, past_key_values=cache, use_cache=True,
                                 logits_to_keep=1)
            cache = out.past_key_values
            if measure:
                observed = actual_mass(queries, cache, spans, self.theta)
            token = out.logits[0, -1].argmax().item()
            if token in self.eos:
                stopped = True
                break
            pieces.append(token)
            current = current.new_tensor([[token]])
        return dict(raw=self.tok.decode(pieces, skip_special_tokens=True), stopped=stopped,
                    n_generated=len(pieces), attention=observed,
                    token_hash=hashlib.sha256(str(pieces).encode()).hexdigest())

    @torch.inference_mode()
    def run(self, messages, tools):
        ids, bounds = compute_message_token_spans(self.tok, messages, tools)
        if len(ids) < 2:
            raise ValueError("empty prompt")
        inputs = torch.tensor([ids], dtype=torch.long, device=self.model.device)
        prefix, last = inputs[:, :-1], inputs[:, -1:]
        base, spans, info = self.observe(prefix, last, messages, bounds)
        plans = age_plans([s["age"] for s in info["spans"]])
        info["prompt_hash"] = hashlib.sha256(str(ids).encode()).hexdigest()
        info["arms"] = {}
        for arm in ARMS:
            # Identical plans reuse exact generations. Never substitute for a
            # sham comparison if any tokens would actually have been replayed.
            same = None
            if not spans and arm.name != "vanilla":
                same = "vanilla"
            elif arm.name == "eligible_fixed":
                if plans["eligible"] == plans["fixed"]:
                    same = "fixed_both"
                elif not any(plans["eligible"]):
                    same = "sham"
            elif arm.name.startswith("qk_") and not any(plans["qk"]):
                same = "sham" if arm.replay else "vanilla"
            if same:
                info["arms"][arm.name] = dict(info["arms"][same], reused=same)
                continue
            t0 = clock(prefix.device)
            cache, count = prepare(self.model, base, prefix, spans, plans, arm,
                                   self.first, self.theta, self.cfg.max_suffix_len)
            t1 = clock(prefix.device)
            result = self.generate(cache, last, spans)
            del cache
            info["arms"][arm.name] = dict(result, replay_tokens=count, prep_ms=1000 * (t1 - t0),
                                          decode_audit_ms=1000 * (clock(prefix.device) - t1))
        return info
