"""One native prefill per view; reuse D5 v2 operators, including its original multi-span rule."""

from __future__ import annotations

import random
from contextlib import nullcontext
from copy import deepcopy

import numpy as np
import torch

from ..d5_gt.mass import observe
from ..d5_gt.run_d5_opt_v2 import (
    PAIRED_ARMS,
    MultiSpanBank,
    exact_odds_attend_chunk,
    generate_opt,
    replay_opt,
)
from ..d5_replay.cache import Span, check_spans
from ..d5_replay.engine import probe_states
from ..d5_replay.legacy import build_atomic_tool_turns, collect_eos_ids, score_units_d3
from ..d5_replay.protocol import fingerprint

TAU = "exact_tau15"
BASE = ("vanilla", "old_d5_fixed_tail", "exact_tau15_early")


def positions(schedule, spans, size):
    if not spans or schedule == "none":
        return ()
    end = spans[-1].end
    if schedule == "early":
        return tuple(range(end, min(size, end + 512)))
    if schedule == "tail":
        return tuple(range(max(end, size - 512), size))
    raise ValueError(schedule)


def region(prompt, msg, turn=False):
    if msg not in prompt.events or prompt.messages[msg]["role"] not in ("assistant", "tool"):
        raise ValueError("not a selectable history message")
    unit = next(u for u in build_atomic_tool_turns(prompt.messages) if msg in u) if turn else [msg]
    return (Span(prompt.bounds[unit[0]][0], prompt.bounds[unit[-1]][1], 1.0),)


def candidates(prompt, x, pred, seed):
    """This code sees one view only. Indices in cached trajectories are not message indices."""
    eligible = [
        j for j, i in enumerate(prompt.events) if prompt.messages[i]["role"] in ("assistant", "tool")
    ]
    if not eligible or pred is None:
        return {}
    if len(pred["scores"]) != len(prompt.events) or pred["index"] not in eligible:
        raise ValueError("detector selected an invalid index")
    z = np.asarray(x["traj"])
    if z.shape != (len(prompt.events), 8, 12) or not np.isfinite(z).all():
        raise ValueError("invalid event trajectories")
    # R4 feature 1 = log(mass / mean_mass) per checkpoint. Final argmax is unchanged.
    rng = random.Random(fingerprint([seed, prompt.tokens]))
    picks = dict(
        c8=pred["index"],
        random=rng.choice(eligible),
        recent=eligible[-1],
        longest=max(eligible, key=lambda j: x["raw_lengths"][j]),
        maxattn=max(eligible, key=lambda j: z[j, -1, 1]),
    )
    return {k: prompt.events[j] for k, j in picks.items()}


class Decode:
    def __init__(self, model, tok, device, d3=None):
        self.model, self.tok, self.device, self.d3 = model, tok, device, d3
        if model.config.model_type not in ("qwen3", "llama") or getattr(
            model.config, "sliding_window", None
        ):
            raise ValueError("D5 comparison requires full attention Qwen3 or Llama")
        self.eos = collect_eos_ids(tok)
        self.layers = model.model.layers
        self.first = int(len(self.layers) * 0.15)
        self.theta = float(model.config.rope_theta)

    @torch.inference_mode()
    def view(self, prompt, cached_view, decisions, legacy, gt=None, full=False, compare=True):
        tokens = torch.tensor([prompt.tokens], device=self.device, dtype=torch.long)
        prefix, last = tokens[:, :-1], tokens[:, -1:]
        n = prefix.size(1)
        call, d3spans = None, ()
        d = self.d3
        with probe_states(self.layers, d.layers) if d else nullcontext() as pre:
            base = self.model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
        if d:
            with probe_states(self.layers, d.layers + [d.decision]) as hq:
                self.model(
                    input_ids=last, past_key_values=deepcopy(base), use_cache=True, logits_to_keep=1
                )
            call, spans = d.select(prompt.messages, prompt.bounds, n, pre, hq, 0.50, 0.50)
            d3spans = tuple(spans)
            # Preserve the original D3 arm above. Here we request its individual
            # message scores before thresholding/max pooling over a tool turn.
            units = score_units_d3(
                prompt.messages,
                prompt.bounds,
                n,
                [pre[i] for i in d.layers],
                d.rank,
                lambda _: [[j] for j in prompt.events],
                hq_list=[hq[i][-1] for i in d.layers],
            )
            best = max(units, key=lambda u: u[1]) if units else None
            d3top = prompt.bounds.index(best[0]) if best else None
            del pre, hq

        decoded = {}

        def generate(spans=(), schedule="none", mode=TAU):
            if not spans and mode != "sham":
                mode, schedule = "zero", "none"
            check_spans(spans, n)
            pos = positions(schedule, spans, n)
            key = tuple(spans), mode, pos
            if key not in decoded:
                work = deepcopy(base)
                bank = MultiSpanBank(base, spans, self.first, self.theta)
                if spans:
                    bank.apply_kv(work, mode)
                if pos:
                    replay_opt(self.model, prefix, work, bank, pos, mode, chunk=128)
                if mode == "sham":
                    # Same alternate attention arithmetic as tau15, no event bias.
                    def same(m, q, k, v, attention_mask, **kw):
                        y = exact_odds_attend_chunk(
                            q, k, v, attention_mask, [], kw.get("scaling") or m.scaling, TAU
                        )
                        return y, None

                    with observe(self.layers[self.first :], same):
                        text = generate_opt(
                            self.model, self.tok, self.eos, work, last, bank, "zero", 192, 128
                        )
                else:
                    text = generate_opt(
                        self.model, self.tok, self.eos, work, last, bank, mode, 192, 128
                    )
                decoded[key] = text
            return decoded[key]

        old = {"vanilla": generate()}
        if d:
            for name, sched, mode in PAIRED_ARMS:
                if name != "vanilla" and (full or name in BASE):
                    old[name] = generate(d3spans, sched, mode)
            old["d3_decode"] = generate(d3spans)
            old["d3_phase_decode"] = generate(d3spans, mode="phase")
            for tag, flag in legacy.items():
                old[tag] = old["exact_tau15_early"] if flag else old["vanilla"]
        if gt:
            old["gt_decode"] = generate((Span(gt[0], gt[1], 1.0),))
        views = {}
        for tag, (seed, pred) in decisions.items():
            picks = candidates(prompt, cached_view, pred, seed)
            active = bool(picks and pred["fire"])
            arms = dict(old)
            if not compare:
                picks = {"c8": picks["c8"]} if picks else {}
                arms["c8_decode"] = generate(region(prompt, picks["c8"])) if active else old["vanilla"]
                views[tag] = dict(picks=picks, active=active, prediction=pred, arms=arms)
                continue
            if d:
                arms["c8_gate_d3_early"] = old["exact_tau15_early"] if active else old["vanilla"]
                if picks:
                    if d3top is None:
                        raise ValueError("D3 returned no candidate on a C8-eligible view")
                    picks["d3_top1"] = d3top
                arms["d3_top1_decode"] = old["vanilla"]
            for name, msg in picks.items():
                if active:
                    arms[name + "_decode"] = generate(region(prompt, msg))
            for name in ("c8", "maxattn", "random", "longest", "recent"):
                arms.setdefault(name + "_decode", old["vanilla"])
            selected = region(prompt, picks["c8"]) if picks else ()
            arms["c8_always_decode"] = generate(selected)
            arms["c8_early"] = generate(selected, "early") if active else old["vanilla"]
            arms["c8_turn_decode"] = (
                generate(region(prompt, picks["c8"], True)) if active else old["vanilla"]
            )
            arms["sham_decode"] = generate(mode="sham") if active else old["vanilla"]
            if full:
                arms["c8_fixed_tail"] = (
                    generate(selected, "tail", "phase") if active else old["vanilla"]
                )
                arms["c8_constant"] = generate(selected, mode="soft_b30") if active else old["vanilla"]
                arms["c8_head"] = (
                    generate(selected, mode="exact_tau15_head") if active else old["vanilla"]
                )
            views[tag] = dict(picks=picks, active=active, prediction=pred, arms=arms)
        return dict(
            p_call=call,
            d3_spans=list(d3spans),
            prompt_hash=fingerprint(prompt.tokens),
            token_match=prompt.token_match,
            boundary_changes=prompt.boundary_changes,
            actual_decodes=len(decoded),
            events=prompt.events,
            bounds=prompt.bounds,
            runs=views,
        )
