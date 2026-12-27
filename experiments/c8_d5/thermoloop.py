"""Single-history API for the v3 local edit, with no benchmark or evaluator dependency."""

from __future__ import annotations

import torch

from closed_loop import HistoFlowD5

from ..d5_replay.legacy import compute_message_token_spans
from .cohort import Prompt
from .fork_audit import Draft
from .thermo_policy import proposals, search
from .turn_rank import DEFAULT, LOCATORS, train_histoflow


class ThermoLoop(HistoFlowD5):
    """Use fit(clean_fit, clean_cal) or fit_cache(path) once per backbone."""

    def _fit(self, fit, cal):
        self.fit_stats, self.predict, _ = train_histoflow(fit, cal, self.seed, self.device)
        return self

    @torch.inference_mode()
    def generate(
        self, messages, tools=None, max_new_tokens=192, top_k=3, repair="local", locator=DEFAULT
    ):
        if self.predict is None:
            raise RuntimeError("call fit or fit_cache first")
        if top_k not in (1, 2, 3) or max_new_tokens < 1 or repair not in ("local", "continuous"):
            raise ValueError("invalid top_k, max_new_tokens or repair")
        if locator not in LOCATORS:
            raise ValueError("unknown HistoFlow locator")
        view, events = self._features(messages, tools)
        ids, bounds = compute_message_token_spans(self.tokenizer, messages, tools)
        prompt = Prompt(messages, ids, bounds, events, False, 0)
        pred = None if view is None else self.predict([view])[0]
        turns, info, _, _ = proposals(prompt, pred, locator)
        draft = Draft(self.model, self.tokenizer, prompt, self.decoder.eos, max_new_tokens)
        text, selected, accepted = draft.native, [], False
        if info["ranks"][locator]:
            ranked = info["ranks"][locator]
            first, groups, final = search(ranked, turns, draft.audit, top_k)
            info.update(audits=[first], groups=groups)
            selected = sorted(j for i in final["units"] for j in turns[i][0])
            accepted = final["accept"]
            if accepted:
                spans = tuple(sorted(turns[i][1] for i in final["units"]))
                text = draft.edit(final) if repair == "local" else draft.continuous(spans)
        return dict(
            text=text,
            intervened=accepted,
            located_messages=info["turns"][info["ranks"][locator][0]]["messages"]
            if info["ranks"][locator]
            else [],
            candidate_messages=selected,
            diagnostics=info,
            cost=draft.cost,
        )
