"""HistoFlow C8 -> one history message -> D5 v2 greedy generation.

Run this file for paired evaluation. Import HistoFlowD5 for label-free, single-request use.
No tool is executed. Training examples and calibration examples must be clean and disjoint.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from experiments.agentflow_traj.data_native import align_decision_turn
from experiments.c8_d5.detector import (
    NativeTrajExtractor,
    build_sweetspot_view,
    calibration,
    decide,
    train_c8,
)
from experiments.c8_d5.engine import TAU, Decode
from experiments.d5_gt.run_d5_opt_v2 import generate_opt
from experiments.d5_replay.cache import Span, check_spans
from experiments.d5_replay.legacy import compute_message_token_spans


class HistoFlowD5:
    """Fit once per backbone. Input histories contain messages and optional tool schemas."""

    def __init__(self, model, tokenizer, seed=42):
        self.model, self.tokenizer, self.seed = model.eval(), tokenizer, seed
        self.device = model.get_input_embeddings().weight.device
        self.decoder = Decode(model, tokenizer, self.device)
        self.extractor = NativeTrajExtractor(model, tokenizer, n_depth=8, max_length=8192)
        self.predict = self.ref = None

    def _features(self, messages, tools):
        if not messages or messages[-1].get("role") not in ("user", "tool"):
            raise ValueError("expected a history ending at a user or tool turn")
        msgs, events = align_decision_turn(messages)
        if len(events) < 2 or not any(msgs[i]["role"] in ("assistant", "tool") for i in events):
            return None, events
        raw = self.extractor.extract_view_record(msgs, events, tools)
        return (build_sweetspot_view(raw, len_free=True) if raw is not None else None), events

    def fit(self, clean_fit, clean_cal):
        """Both arguments are iterables of dict(messages=[...], tools=[...])."""

        def collect(rows):
            views = []
            for r in rows:
                v, _ = self._features(r["messages"], r.get("tools"))
                if v is not None:
                    views.append(v)
            return views

        return self._fit(collect(clean_fit), collect(clean_cal))

    def fit_cache(self, path):
        """Use a trusted, locally produced R4 cache. Test records are never used for fitting."""
        cache = torch.load(path, map_location="cpu", weights_only=False)
        if cache["meta"]["checkpoints"] != self.extractor.checkpoints:
            raise ValueError("cache and backbone depth checkpoints differ")

        def split(name):
            return [
                build_sweetspot_view(r["clean"], len_free=True)
                for r in cache["records"]
                if r["split"] == name
            ]

        return self._fit(split("fit"), split("cal"))

    def _fit(self, fit, cal):
        scores, predict = train_c8(fit, cal, self.seed, self.device)
        self.ref = calibration(cal, scores)
        self.predict = predict
        return self

    @torch.inference_mode()
    def generate(self, messages, tools=None, max_new_tokens=192):
        """No GT, paired clean view, dataset ID, or D3 checkpoint is needed."""
        if self.predict is None:
            raise RuntimeError("call fit or fit_cache first")
        if max_new_tokens < 1:
            raise ValueError("positive generation budget required")
        view, events = self._features(messages, tools)
        ids, bounds = compute_message_token_spans(self.tokenizer, messages, tools)
        if len(ids) < 2 or len(ids) + max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("input plus generation budget exceeds supported context")
        decision, chosen, spans = None, None, []
        if view is not None:
            decision = decide(view, self.predict([view])[0], self.ref)
            chosen = events[decision["index"]]
            if decision["fire"]:
                if messages[chosen]["role"] not in ("assistant", "tool"):
                    raise ValueError("unsafe event mapping")
                spans = [Span(*bounds[chosen], 1.0)]
                check_spans(spans, len(ids) - 1)
        tokens = torch.tensor([ids], device=self.device, dtype=torch.long)
        cache = self.model(input_ids=tokens[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        bank = SimpleNamespace(first=self.decoder.first, spans=spans)
        text = generate_opt(
            self.model,
            self.tokenizer,
            self.decoder.eos,
            cache,
            tokens[:, -1:],
            bank,
            TAU if spans else "zero",
            max_new_tokens,
            128,
        )
        return dict(
            text=text,
            intervened=bool(spans),
            message_index=chosen,
            token_span=list(spans[0][:2]) if spans else None,
            event_indices=events,
            detector=decision,
        )


if __name__ == "__main__":
    from experiments.c8_d5.run import main

    main()
