"""Single-history API for the v3 local edit, with no benchmark or evaluator dependency."""

from __future__ import annotations

import torch

from closed_loop import HistoFlowD5

from ..d5_replay.legacy import compute_message_token_spans
from .cohort import Prompt
from .detector import calibration, decide, train_c8
from .fork_audit import Draft
from .thermo_policy import proposals, search
from .turn_rank import PairRank


class ThermoLoop(HistoFlowD5):
    """Use fit(clean_fit, clean_cal) or fit_cache(path) once per backbone."""

    def _fit(self, fit, cal):
        scores, self.predict = train_c8(fit, cal, self.seed, self.device)
        self.ref = calibration(cal, scores)
        self.pair_rank = PairRank(fit, cal, scores)
        return self

    @torch.inference_mode()
    def generate(self, messages, tools=None, max_new_tokens=192, top_k=3, repair="local"):
        if self.predict is None:
            raise RuntimeError("call fit or fit_cache first")
        if top_k not in (1, 2, 3) or max_new_tokens < 1 or repair not in ("local", "continuous"):
            raise ValueError("invalid top_k, max_new_tokens or repair")
        view, events = self._features(messages, tools)
        ids, bounds = compute_message_token_spans(self.tokenizer, messages, tools)
        prompt = Prompt(messages, ids, bounds, events, False, 0)
        pred = None if view is None else decide(view, self.predict([view])[0], self.ref)
        turns, info, _, _ = proposals(prompt, pred, view, self.pair_rank)
        draft = Draft(self.model, self.tokenizer, prompt, self.decoder.eos, max_new_tokens)
        text, selected, accepted = draft.native, [], False
        if info["ranks"]["pair"]:
            order, probes, groups, _, final = search(
                info["ranks"]["pair"], turns, draft.audit, top_k
            )
            info["ranks"]["active"] = order
            info.update(audits=probes, groups=groups)
            selected = sorted(j for i in final["units"] for j in turns[i][0])
            accepted = final["accept"]
            if accepted:
                spans = tuple(sorted(turns[i][1] for i in final["units"]))
                text = draft.edit(final) if repair == "local" else draft.continuous(spans)
        return dict(
            text=text,
            intervened=accepted,
            candidate_messages=selected,
            diagnostics=info,
            cost=draft.cost,
        )
