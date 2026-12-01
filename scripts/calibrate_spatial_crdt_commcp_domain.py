#!/usr/bin/env python3
"""Fit A/B score quantiles on development Patch entities without reading QA answers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from spatial_crdt_v4_comparison import GATE_SCORE, GATE_VERSION


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dev-run", "fixture-calibration", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    ref = json.loads(a.fixture_calibration.read_text())
    traces = a.dev_run / "traces.jsonl"
    config = json.loads((a.dev_run / "config.json").read_text())
    done = json.loads((a.dev_run / "done.json").read_text())
    tokenizer_sha = config["model_config_sha256"]["tokenizer.json"]
    if (ref["version"] != GATE_VERSION or ref["score_type"] != GATE_SCORE
        or ref["tokenizer_sha256"] != tokenizer_sha or ref["model"] != Path(config["model"]).name
        or config["calibration_sha256"] != sha256(a.fixture_calibration.read_bytes()).hexdigest()):
        raise ValueError("Development log does not use the declared gate score")
    groups = {}
    seen = set()
    lines = traces.read_text().splitlines()
    if len(lines) != done["rows"]:
        raise ValueError("Incomplete development run")
    for line in lines:
        row = json.loads(line)
        if row["mode"] != "commcp_gate":
            continue
        sid = row["sample_id"]
        seen.add(sid)
        for e in row["calls"]:
            # Gate scored the post-boundary entity labels from each selected Patch.
            labels = {o["args"]["entity_id"]: o["args"]["label"] for o in e.get("parsed_ops", [])
                      if o["op"] == "add_entity"}
            for entity, (winner, score, _) in e.get("gate", {}).items():
                key = (sid, labels[entity])
                previous = groups.setdefault(key, (winner, score))
                if previous != (winner, score):
                    raise ValueError("Repeated (question, label) has inconsistent cached scores")
    if seen != set(config["sample_ids"]):
        raise ValueError("Development question inventory differs")
    strata = {k: [score for win, score in groups.values() if win == k] for k in "AB"}
    if min(map(len, strata.values())) < 5:
        raise ValueError("Too few unique development labels in an A/B stratum")
    quantiles = ref["quantiles"]
    data = dict(version=GATE_VERSION, score_type=GATE_SCORE, model=ref["model"], tokenizer_sha256=tokenizer_sha,
                domain="EgoTeam Habitat four-robot development Patches",
                thresholds={k: float(np.quantile(v, quantiles[k])) for k,v in strata.items()}, quantiles=quantiles,
                strata_sizes={k:len(v) for k,v in strata.items()}, strata_unique_scores={k:len(set(v)) for k,v in strata.items()},
                dev_sample_ids=config["sample_ids"], dev_manifest_sha256=config["manifest_sha256"],
                dev_traces_sha256=sha256(traces.read_bytes()).hexdigest(),
                dev_abcd_scores=[dict(sample_id=sid, label=label, winner=win, score=score)
                                 for (sid,label),(win,score) in sorted(groups.items())])
    with a.out.open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
