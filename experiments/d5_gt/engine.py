"""Known-span repair. The intervention accepts a Prompt, never a dataset row."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy

import torch

from ..d5_replay.engine import clock
from ..d5_replay.legacy import collect_eos_ids
from ..d5_replay.protocol import fingerprint
from ..d5_replay.qk import capture_queries
from .design import arms, policies
from .mass import BIAS_MODES, Bank, attend, observe
from .window import PrefillProbe, final_probe, replay, schedules


class Repair:
    def __init__(self, model, tok, args):
        self.model = model.eval()
        self.tok, self.args = tok, args
        self.layers = model.model.layers
        self.first = int(len(self.layers) * 0.15)
        self.arm_list = arms(args.suite)
        self.eos = {x for x in collect_eos_ids(tok) if x is not None and
                    x != getattr(tok, "unk_token_id", None)}
        if not self.eos:
            raise ValueError("missing EOS token")
        cfg = model.config
        if (cfg.model_type not in {"qwen3", "llama"} or len(self.layers) < 3
                or cfg._attn_implementation != "sdpa" or getattr(cfg, "sliding_window", None)
                or "sliding_attention" in (getattr(cfg, "layer_types", None) or [])):
            raise ValueError("requires a dense full-attention Qwen3 or Llama with SDPA")
        self.theta = float(cfg.rope_theta)

    def generate(self, last, cache, bank=None, mode="zero"):
        pieces = []
        end_token = None

        def dynamic(m, q, k, v, attention_mask, **kwargs):
            return attend(m, q, k, v, attention_mask, bank, mode, self.args.chunk, kwargs)

        context = observe(self.layers[self.first:], dynamic) if mode in BIAS_MODES else nullcontext()
        with context:
            current = last
            for step in range(self.args.max_new_tokens):
                if mode == "guard":
                    bank.stage = "last_prompt" if step == 0 else "continuation"
                out = self.model(input_ids=current, past_key_values=cache,
                                 use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                token = int(out.logits[0, -1].argmax())
                if token in self.eos:
                    end_token = token
                    break
                pieces.append(token)
                current = current.new_tensor([[token]])
        return dict(raw=self.tok.decode(pieces, skip_special_tokens=True),
                    token_hash=fingerprint(pieces), n_generated=len(pieces),
                    stopped=end_token is not None, end_token=end_token)

    @torch.inference_mode()
    def deletion_reference(self, ids):
        """Run a separate correct-position, full prefill of the deleted history."""
        start = clock(self.model.device)
        t = torch.tensor([ids], device=self.model.device)
        cache = self.model(input_ids=t[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        ready = clock(t.device)
        out = self.generate(t[:, -1:], cache)
        return dict(out, prep_ms=(ready-start)*1000, decode_ms=(clock(t.device)-ready)*1000,
                    replay_tokens=0, recompute_tokens=len(ids)-1)

    def prefill(self, prefix, last, prompt):
        args = self.args
        need = prompt.suffix > args.budget and any(
            a.schedule in {"path", "read", "write"} for a in self.arm_list)
        tap = PrefillProbe(self.layers, prompt, self.theta, args.chunk)
        started = clock(prefix.device)
        context = observe([self.layers[i] for i in tap.indices], tap) if need else nullcontext()
        with context:
            base = self.model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        after = clock(prefix.device)
        with capture_queries(self.layers, self.first) as queries:
            live = self.model(input_ids=last, past_key_values=deepcopy(base),
                              use_cache=True, logits_to_keep=1).past_key_values
        info, read = final_probe(queries, live, prompt, self.theta, args.tau, need)
        del live
        scores = None
        diagnostics = dict(qk=info, probe_layers=tap.indices, prefill_with_probe_ms=(after-started)*1000)
        if need:
            if sorted(tap.writes) != tap.indices:
                raise RuntimeError("missing write probe")
            scores = torch.stack(list(tap.writes.values())).mean(0)
            diagnostics.update(write=scores.tolist(), read=read.tolist())
        windows = schedules(prompt, args.budget, scores, read)
        diagnostics["probe_and_plan_ms"] = (clock(prefix.device)-after)*1000
        return base, windows, diagnostics

    @torch.inference_mode()
    def run(self, prompt):
        """Run all non-deletion arms before observing the reference or scoring any output."""
        prompt.validate()
        t = torch.tensor([prompt.tokens], dtype=torch.long, device=self.model.device)
        prefix, last = t[:, :-1], t[:, -1:]
        base, windows, diagnostics = self.prefill(prefix, last, prompt)
        bank = Bank(base, prompt, self.first, self.theta)
        results, completed = {}, {}
        for a in self.arm_list:
            if a.name == "delete_gt":
                continue
            where = windows[a.schedule]
            before, after = policies(a, diagnostics["qk"]["age"])
            if not where:
                before = ("zero", 0)
            key = (where, before, after, a.schedule == "native")
            if key in completed:
                other = completed[key]
                results[a.name] = dict(results[other], reused=other)
                continue
            start = clock(t.device)
            work = deepcopy(base)
            if where:
                if before[0] != "zero":
                    bank.apply(work, before)
                if a.schedule == "native":
                    work.crop(where[0])
                    work = self.model(input_ids=prefix[:, where[0]:], past_key_values=work,
                                      use_cache=True, logits_to_keep=1).past_key_values
                else:
                    replay(self.model, prefix, work, bank, where, before[0], self.args.chunk)
            if before != after:
                bank.apply(work, after)
            if work.get_seq_length() != prefix.size(1):
                raise RuntimeError("intervention changed cache length")
            ready = clock(t.device)
            answer = self.generate(last, work, bank, after[0])
            del work
            results[a.name] = dict(answer, prep_ms=(ready-start)*1000, replay_tokens=len(where),
                                   decode_ms=(clock(t.device)-ready)*1000)
            completed[key] = a.name
        # Persist non-trivial selections. All deterministic windows can be
        # reconstructed from the GT endpoints and the public budget.
        diagnostics["positions"] = {k: list(v) for k, v in windows.items()
                                    if k in {"path", "write", "read"} and v != windows["tail"]}
        diagnostics["guard"] = bank.stats()
        return results, diagnostics
