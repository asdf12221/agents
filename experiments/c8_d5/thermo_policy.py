"""ThermoLoop v3. Predict on one history, then evaluate outside this module."""

from __future__ import annotations

from .fork_audit import CAP
from .run_thermoloop import c8_ranked_turns, get_atomic_candidate_turns
from .turn_rank import DEFAULT, LOCATORS, rank_turns


def proposals(prompt, pred, locator=DEFAULT):
    if locator not in LOCATORS:
        raise ValueError("unknown HistoFlow locator")
    turns = get_atomic_candidate_turns(prompt)
    ranks, stats = rank_turns(prompt, turns, pred)
    legacy, single, fire = c8_ranked_turns(prompt, turns, pred)
    if ranks["c8"] != legacy:
        raise ValueError("rank mismatch with v2")
    top_messages = {}
    if pred is not None:
        for name in LOCATORS:
            scores = pred["scores"] if name == "c8" else pred["variants"][name]
            eligible = [
                i for i, j in enumerate(prompt.events) if prompt.messages[j]["role"] != "user"
            ]
            # Hybrid scores have a positive lower bound. The R4 log ratio
            # preserves order and breaks ties by the first eligible message.
            top_messages[name] = (
                prompt.events[max(eligible, key=scores.__getitem__)] if eligible else None
            )
    return (
        turns,
        dict(ranks=ranks, turns=stats, locator=locator, top_messages=top_messages),
        single,
        fire,
    )


def search(ranked, turns, audit, depth):
    """Test only nested prefixes of an immutable HistoFlow ranking."""
    if depth not in (1, 2, 3) or not ranked:
        raise ValueError("expected a nonempty ranking and a depth of 1 to 3")

    def check(indices):
        spans = tuple(sorted(turns[i][1] for i in indices))
        return dict(units=list(indices), **audit(spans))

    first = check(ranked[:1])
    compound = []
    current = first
    for end in range(2, min(depth, len(ranked)) + 1):
        # A flip, even one vetoed by entropy, or numerical drift stops search.
        if current["flip"] or current["mismatch"] is not None:
            break
        current = check(ranked[:end])
        compound.append(current)
    final = current if current["flip"] else first
    return first, compound, final


def predict(draft, prompt, pred, depth=3, full=False, locator=DEFAULT):
    """The main arm and controls share prefix, candidate scores and audit passes."""
    turns, info, single, fire = proposals(prompt, pred, locator)
    ranks = info["ranks"]
    info.update(audits=[], groups=[], legacy={}, arms={})
    arms = info["arms"]

    def arm(name, group=(), accepted=False, text=None):
        selected = [j for i in group for j in turns[i][0]]
        arms[name] = dict(
            candidate=selected,
            triggered=bool(accepted),
            text=draft.native if text is None else text,
        )

    arm("vanilla")
    old = (
        "c8_base",
        "c8_turn_p10",
        "c8_strict_tau15",
        "c8_surg_cap05_early",
        "c8_dual_strict",
        "c8_flip_only",
        "c8_masked_strict",
        "c8_linked_strict",
    )
    new = ("flow_first", "flow_local", "joint_continuous", "v3_local", "c8_local")
    extra = (
        "c8_always_turn",
        "flow_matched_peak",
        "flow_first_64",
        "joint_flip_only",
        "c8_masked_local",
        "joint_early",
        "sham",
    )
    if not ranks["c8"]:
        for name in old + new + (extra if full else ()):
            arm(name)
        return info

    c8 = ranks["c8"][0]
    top_span = turns[c8][1]
    info["legacy"] = dict(p=pred.get("p"), fire=fire, top_message=prompt.events[pred["index"]])
    arm("c8_base", (), fire, draft.continuous((single,)) if fire else None)
    arms["c8_base"]["candidate"] = [info["legacy"]["top_message"]]
    arm("c8_turn_p10", [c8], fire, draft.continuous((top_span,)) if fire else None)

    def strict(name, i):
        span = turns[i][1]
        rec = draft.legacy(span)
        ok = rec["any_flip"] and rec["dH_pk"] <= 0
        arm(name, [i], ok, draft.continuous((span,)) if ok else None)
        info["legacy"][name] = rec
        return rec

    audit = strict("c8_strict_tau15", c8)
    strict("c8_masked_strict", ranks["c8_masked"][0])
    strict("c8_linked_strict", ranks["c8_linked"][0])
    flip = bool(audit["any_flip"])
    arm("c8_flip_only", [c8], flip, draft.continuous((top_span,)) if flip else None)
    cap = draft.legacy(top_span, CAP)
    info["legacy"]["cap05"] = cap
    accept = 1 <= cap["n_flips"] <= 2 and cap["dH_pk"] <= 0
    arm(
        "c8_surg_cap05_early",
        [c8],
        accept,
        draft.continuous((top_span,), CAP, early=True) if accept else None,
    )
    if arms["c8_strict_tau15"]["triggered"]:
        arms["c8_dual_strict"] = dict(arms["c8_strict_tau15"])
    else:
        arm("c8_dual_strict", [c8], accept, draft.continuous((top_span,), CAP) if accept else None)

    first, groups, final = search(ranks[locator], turns, draft.audit, depth)
    info["audits"], info["groups"] = [first], groups

    def repair(name, decision, style="continuous", passed=None):
        units = decision["units"]
        accepted = decision["accept"] if passed is None else passed
        text = None
        if accepted:
            spans = tuple(sorted(turns[i][1] for i in units))
            text = (
                draft.edit(decision)
                if style == "local"
                else draft.continuous(spans, early=style == "early")
            )
        arm(name, units, accepted, text)

    repair("flow_first", first)
    repair("flow_local", first, "local")
    repair("c8_local", search(ranks["c8"], turns, draft.audit, depth)[2], "local")
    repair("joint_continuous", final)
    repair("v3_local", final, "local")
    if full:
        arm("c8_always_turn", [c8], True, draft.continuous((top_span,)))
        pre = first
        repair("flow_matched_peak", pre, passed=pre["flip"] and pre["dh_peak"] <= 0)
        repair(
            "flow_first_64", pre, passed=pre["accept"] and not pre["at_stop"] and pre["first"] < 64
        )
        repair("joint_flip_only", final, passed=final["flip"])
        repair("c8_masked_local", search(ranks["c8_masked"], turns, draft.audit, depth)[2], "local")
        repair("joint_early", final, "early")
        # Same custom kernel as D5 but no bias. Quantify numerical drift
        # on precisely the prompts selected by the main gate.
        arm("sham", final["units"], final["accept"], draft.sham() if final["accept"] else None)
    return info
