"""ThermoLoop v3. Predict on one history, then evaluate outside this module."""

from __future__ import annotations

from .fork_audit import CAP
from .run_thermoloop import c8_ranked_turns, get_atomic_candidate_turns
from .turn_rank import rank_turns


def proposals(prompt, pred, view, ranker):
    turns = get_atomic_candidate_turns(prompt)
    prior, pair, stats = rank_turns(prompt, turns, pred, view, ranker)
    legacy, single, fire = c8_ranked_turns(prompt, turns, pred)
    if prior != legacy:
        raise ValueError("rank mismatch with v2")
    return turns, dict(ranks=dict(c8=prior, pair=pair), turns=stats), single, fire


def search(ranked, turns, audit, depth):
    """Promote candidates with a real draft fork. Do not search by entropy sign."""

    def check(indices):
        spans = tuple(sorted(turns[i][1] for i in indices))
        return dict(units=list(indices), **audit(spans))

    probes = [check([j]) for j in ranked[:depth]]
    active = [r for r in probes if r["flip"]]
    order = [r["units"][0] for r in active]
    order.extend(j for j in ranked if j not in order)
    chosen = active[0] if active else probes[0]
    compound = []
    # A candidate with a flip but positive dH vetoes repair. Trying more
    # alternatives until one passes dH would bias the verification.
    if not active and all(r["mismatch"] is None for r in probes):
        for end in range(2, len(probes) + 1):
            joint = check(ranked[:end])
            compound.append(joint)
            if joint["flip"] or joint["mismatch"] is not None:
                break
    final = compound[-1] if compound and compound[-1]["flip"] else chosen
    return order, probes, compound, chosen, final


def predict(draft, prompt, pred, view, ranker, depth=3, full=False):
    """The main arm and controls share prefix, candidate scores and audit passes."""
    turns, info, single, fire = proposals(prompt, pred, view, ranker)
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
        "pair_strict",
    )
    new = ("pair_first", "rerank_first", "joint_continuous", "v3_local")
    extra = (
        "c8_always_turn",
        "pair_matched_peak",
        "pair_first_64",
        "joint_flip_only",
        "c8_local",
        "joint_early",
        "sham",
    )
    if not ranks["c8"]:
        ranks["active"] = []
        for name in old + new + (extra if full else ()):
            arm(name)
        return info

    c8, pair = ranks["c8"][0], ranks["pair"][0]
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
    strict("pair_strict", pair)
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

    order, probes, groups, chosen, final = search(ranks["pair"], turns, draft.audit, depth)
    ranks["active"] = order
    info["audits"], info["groups"] = probes, groups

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

    repair("pair_first", probes[0])
    repair("rerank_first", chosen)
    repair("joint_continuous", final)
    repair("v3_local", final, "local")
    if full:
        arm("c8_always_turn", [c8], True, draft.continuous((top_span,)))
        pre = probes[0]
        repair("pair_matched_peak", pre, passed=pre["flip"] and pre["dh_peak"] <= 0)
        repair(
            "pair_first_64", pre, passed=pre["accept"] and not pre["at_stop"] and pre["first"] < 64
        )
        repair("joint_flip_only", final, passed=final["flip"])
        first = dict(units=[c8], **draft.audit((top_span,)))
        repair("c8_local", first, "local")
        repair("joint_early", final, "early")
        # Same custom kernel as D5 but no bias. Quantify numerical drift
        # on precisely the prompts selected by the main gate.
        arm("sham", final["units"], final["accept"], draft.sham() if final["accept"] else None)
    return info
