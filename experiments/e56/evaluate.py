"""One draft per side. Truth enters only after all detector/repair predictions."""

from __future__ import annotations
import torch
from ..c8_d5.cohort import family, grade
from ..c8_d5.fork_audit import Draft
from ..c8_d5.run_thermoloop import c8_ranked_turns, get_atomic_candidate_turns
from .sources import stable

POLICIES = ("strict", "fork", "message")


def predict(prompt, draft, decisions):
    turns = get_atomic_candidate_turns(prompt)
    arms = {"vanilla": dict(text=draft.native, triggered=False)}
    loc = {}
    for name, d in decisions.items():
        if d is not None and (
            len(d["scores"]) != len(prompt.events)
            or not 0 <= d["index"] < len(prompt.events)
        ):
            raise ValueError("prediction not aligned with prompt")
        indices, span, fire = c8_ranked_turns(prompt, turns, d)
        choices = {}
        diag = dict(selected=[], message=None, fire=False, matched=d is not None)
        if d is not None:
            diag.update(
                message=prompt.events[d["index"]], fire=bool(d["fire"]), p=d["p"]
            )
        if indices:
            msgs, top = turns[indices[0]]
            old = draft.legacy(top)
            strict = bool(old["any_flip"] and old["dH_pk"] <= 0)
            audit = draft.audit((top,))
            diag.update(
                selected=msgs,
                flip=bool(old["any_flip"]),
                dh=float(old["dH_pk"]),
                first=audit["first"],
                mismatch=audit["mismatch"],
                dh_first=audit["dh_first"],
            )
            if strict:
                choices["strict"] = draft.continuous((top,))
            if audit["accept"]:
                choices["fork"] = draft.edit(audit)
            if fire:
                choices["message"] = draft.continuous((span,))
        for policy in POLICIES:
            arms[name + "_" + policy] = dict(
                text=choices.get(policy, draft.native), triggered=policy in choices
            )
        loc[name] = diag
    return dict(
        arms=arms,
        loc=loc,
        cost=dict(draft.cost),
        aligned=prompt.token_match,
        boundary_changes=prompt.boundary_changes,
    )


@torch.inference_mode()
def evaluate(item, model, tok, eos, predictions, metrics):
    idx, views, ix, ref, truth = item
    results = {}
    for side in ("polluted", "clean"):
        prompt = views[side]
        one = {
            k: v[side][ix] if ix is not None else None for k, v in predictions.items()
        }
        draft = Draft(model, tok, prompt, eos)
        results[side] = predict(prompt, draft, one)
        del draft
    for res in results.values():
        for arm in res["arms"].values():
            text = arm.pop("text")
            arm.update(grade("cp", metrics, ref, text), text_sha=stable(text))
    for diag in results["polluted"]["loc"].values():
        diag.update(
            message_hit=diag["message"] in truth,
            turn_hit=bool(set(diag["selected"]).intersection(truth)),
        )
    return dict(
        uid=ref["id"],
        family=family("cp", ref),
        index=idx,
        matched=ix is not None,
        positive=truth,
        **results,
    )
