"""Fixed-draft tests and a localized edit followed by native autoregressive decoding."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import torch

from ..d5_gt.mass import observe
from ..d5_gt.run_d5_opt_v2 import exact_odds_attend_chunk, replay_opt
from ..d5_replay.cache import check_spans
from .run_thermoloop import _causal_action_mask, _ent_vec, _kl_vec, generate_ids_opt
from .run_thermoloop_v2 import fast_base_action_pass, thermo_audit_turn

TAU = "exact_tau15"
CAP = "exact_cap05_head"


def audit_input(last, draft, budget):
    """When generation stopped naturally, also probe the step that emitted EOS."""
    ended = len(draft) < budget
    context = draft if ended else draft[:-1]
    return torch.cat((last, last.new_tensor([context])), dim=1), ended


def compare(control, changed, draft, eos):
    """Ignore positions after the first disagreement with the native draft.

    A greedy flip at the first observed fork is interpretable on that prefix.
    Subsequent positions were forced to follow the draft and are diagnostics only.
    """
    if control.shape != changed.shape or len(control) not in (len(draft), len(draft) + 1):
        raise ValueError("unaligned draft logits")
    y0 = control.argmax(-1).tolist()
    y1 = changed.argmax(-1).tolist()
    h0, h1 = _ent_vec(control), _ent_vec(changed)
    kl = _kl_vec(control, changed)
    if not all(torch.isfinite(t).all() for t in (kl, h0, h1)):
        raise ValueError("nonfinite audit statistics")
    mismatch = next(
        (
            i
            for i, token in enumerate(y0)
            if (token != draft[i] if i < len(draft) else token not in eos)
        ),
        None,
    )
    flips = [i for i, (x, y) in enumerate(zip(y0, y1)) if x != y and not (x in eos and y in eos)]
    first = flips[0] if flips else None
    peak = int(kl.argmax())
    valid = first is not None and (mismatch is None or mismatch > first)
    dh = float(h1[first] - h0[first]) if first is not None else None
    return dict(
        steps=len(control),
        mismatch=mismatch,
        flips=len(flips),
        first=first,
        at_stop=first == len(draft),
        peak=peak,
        kl_peak=float(kl[peak]),
        dh_peak=float(h1[peak] - h0[peak]),
        dh_first=dh,
        kl_first=float(kl[first]) if first is not None else None,
        alternative=y1[first] if valid else None,
        flip=valid,
        accept=bool(valid and dh <= 0.0),
    )


class Draft:
    """One prompt and one native draft. No paired data or target answers."""

    def __init__(self, model, tok, prompt, eos, budget=192):
        self.model, self.tok, self.eos = model, tok, eos
        self.budget = budget
        self.first = int(len(model.model.layers) * 0.15)
        device = model.get_input_embeddings().weight.device
        ids = torch.tensor([prompt.tokens], dtype=torch.long, device=device)
        if (
            len(prompt.tokens) < 2
            or len(prompt.tokens) + budget > model.config.max_position_embeddings
        ):
            raise ValueError("unsupported context size")
        self.prefix, self.last = ids[:, :-1], ids[:, -1:]
        self.base = model(input_ids=self.prefix, use_cache=True, logits_to_keep=1).past_key_values
        self.draft = generate_ids_opt(
            model, eos, self.base, self.last, self.bank(()), "zero", budget
        )
        self.native = self.decode(self.draft)
        self.act, self.ended = audit_input(self.last, self.draft, budget)
        self.mask = _causal_action_mask(self.prefix.size(1), self.act.size(1), device, model.dtype)
        self.cost = dict(
            v2_passes=0,
            matched_passes=0,
            regenerations=0,
            replay_tokens=0,
            fork_edits=0,
            draft_tokens=len(self.draft),
        )
        self._old = self._control = None
        self._legacy, self._checks, self._texts = {}, {}, {}

    def bank(self, spans):
        # Exact attention modes use unrotated KV. No RoPE bank allocation.
        return SimpleNamespace(first=self.first, spans=spans, base=self.base)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def legacy(self, span, mode=TAU):
        """Literal v2 reference, including native SDPA vs custom CF arithmetic."""
        if self._old is None:
            self._old = fast_base_action_pass(self.model, self.base, self.last, self.draft[:64])
            self.cost["v2_passes"] += 1
        key = span, mode
        if key not in self._legacy:
            self._legacy[key] = thermo_audit_turn(
                self.model, self.base, self._old, span, self.first, mode
            )
            self.cost["v2_passes"] += 1
        return self._legacy[key]

    def _logits(self, spans):
        # Empty spans and suppressed spans run through the SAME attention kernels.
        check_spans(spans, self.prefix.size(1))

        def custom(layer, q, k, v, attention_mask, **kwargs):
            scale = kwargs.get("scaling") or layer.scaling
            heads = exact_odds_attend_chunk(q, k, v, self.mask, spans, scale, TAU)
            return heads, None

        with observe(self.model.model.layers[self.first :], custom):
            out = self.model(
                input_ids=self.act,
                attention_mask=self.mask,
                past_key_values=deepcopy(self.base),
                use_cache=True,
            )
        self.cost["matched_passes"] += 1
        return out.logits[0].detach().float().cpu()

    def audit(self, spans):
        if self._control is None:
            self._control = self._logits(())
        if spans not in self._checks:
            self._checks[spans] = compare(self._control, self._logits(spans), self.draft, self.eos)
        return self._checks[spans]

    def continuous(self, spans, mode=TAU, early=False):
        """Real greedy decoding with the selected intervention active throughout."""
        if not spans:
            return self.native
        key = spans, mode, early
        if key not in self._texts:
            check_spans(spans, self.prefix.size(1))
            bank = self.bank(spans)
            work = self.base
            if early:
                start = spans[-1].end
                positions = tuple(range(start, min(self.prefix.size(1), start + 512)))
                if positions:
                    work = deepcopy(self.base)
                    replay_opt(self.model, self.prefix, work, bank, positions, mode, chunk=128)
                    self.cost["replay_tokens"] += len(positions)
            ids = generate_ids_opt(self.model, self.eos, work, self.last, bank, mode, self.budget)
            self._texts[key] = self.decode(ids)
            self.cost["regenerations"] += 1
        return self._texts[key]

    def sham(self):
        if "sham" not in self._texts:

            def noop(layer, q, k, v, attention_mask, **kwargs):
                scale = kwargs.get("scaling") or layer.scaling
                return exact_odds_attend_chunk(q, k, v, attention_mask, (), scale, TAU), None

            with observe(self.model.model.layers[self.first :], noop):
                ids = generate_ids_opt(
                    self.model, self.eos, self.base, self.last, self.bank(()), "zero", self.budget
                )
            self._texts["sham"] = self.decode(ids)
            self.cost["regenerations"] += 1
        return self._texts["sham"]

    def edit(self, decision):
        """Commit the first CF alternative token and lift suppression immediately.

        Rebuild only the generated prefix with native attention. Never carry a KV
        cache from the suppressed pass over into the continuation.
        """
        if not decision["flip"]:
            raise ValueError("no prefix-consistent flip")
        j, other = decision["first"], decision["alternative"]
        key = ("edit", j, other)
        if key not in self._texts:
            ids = self.draft[:j]
            if other not in self.eos:
                ids = ids + [other]
                if len(ids) < self.budget:
                    cur = torch.cat((self.last, self.last.new_tensor([ids])), dim=1)
                    cache = deepcopy(self.base)
                    for _ in range(self.budget - len(ids)):
                        out = self.model(
                            input_ids=cur, past_key_values=cache, use_cache=True, logits_to_keep=1
                        )
                        cache = out.past_key_values
                        token = int(out.logits[0, -1].argmax())
                        if token in self.eos:
                            break
                        ids.append(token)
                        cur = cur.new_tensor([[token]])
            self._texts[key] = self.decode(ids)
            self.cost["fork_edits"] += 1
        return self._texts[key]
