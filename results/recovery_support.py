"""Preflight the next matching rules on the retention pilot. No imputation of missing edits."""

from review_retention import data
from recovery.metrics import match
from recovery.support import overlap

for m in (1, 2):
    for edited in (True, False):
        group = data(m, e=edited)
        for x in group:
            x["ever"] = int(x["event"] != "absent")
            if edited:
                x["center_net"] = x["center"] - x["actual"]
        pairs = list(match(group, True, 0.5))
        print(
            m,
            "edited" if edited else "baseline support only",
            len(group),
            len(pairs),
            len({x["family"] for x, _, _ in pairs}),
        )
        if edited:
            print(overlap(group, 32, True))
