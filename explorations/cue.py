"""Test whether an otherwise unchanged request follows both true and false hints."""

from pollution_run import behavior as collect
from explorations.metrics import avg, behavior, changes, pairs

PRIMARY = {"cue": "d3/s1_minus_s2/follows_both"}
__all__ = ["collect", "metrics", "PRIMARY"]


def metrics(rows):
    triples = []
    for group in pairs(rows, "cue"):
        arms = {r["cue"]: r for r in group}
        if (
            len(group) != 3
            or set(arms) != {"truth", "wrong", "neutral"}
            or len({r["history"] for r in group}) != 1
        ):
            raise ValueError("Cue pairing incomplete")
        triples.append([arms[a] for a in ("neutral", "truth", "wrong")])
    neutral, truth, wrong = zip(*triples)
    output = {}
    for arm, sub in zip(("neutral", "truth", "wrong"), (neutral, truth, wrong)):
        output.update({arm + "/" + k: v for k, v in behavior(sub).items()})
    for arm, sub in (("truth", truth), ("wrong", wrong)):
        output.update({arm + "/" + k: v for k, v in changes(neutral, sub).items()})
    output.update(
        follows_both=avg(
            triples, lambda z: z[1]["choice"] == "correct" and z[2]["choice"] == "foil"
        ),
        opposite_both=avg(
            triples, lambda z: z[1]["choice"] == "foil" and z[2]["choice"] == "correct"
        ),
        correct_both=avg(triples, lambda z: z[1]["choice"] == z[2]["choice"] == "correct"),
        repaired_follows_wrong=avg(
            triples,
            lambda z: z[0]["choice"] != "correct"
            and z[1]["choice"] == "correct"
            and z[2]["choice"] == "foil",
        ),
        neutral_to_wrong_foil=avg(
            triples, lambda z: z[0]["choice"] == "correct" and z[2]["choice"] == "foil"
        ),
        hint_half_diff=(output["truth/B"] - output["wrong/B"]) / 2,
        route_half_sum=(output["truth/B"] + output["wrong/B"]) / 2,
    )
    return output
