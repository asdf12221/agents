#!/usr/bin/env python3
"""Calibrate the Qwen CommCP-style QA gate on an independent object fixture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from run_commcp_relevance import fixture
from spatial_crdt_v4_comparison import GATE_SYSTEM, GATE_VERSION, gate_prompt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","model","fixture","out"):
        p.add_argument("--"+name, type=Path, required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.source.resolve()))
    import torch
    from spatial_crdt.vlm_backend import HFQwen3VLBackend
    from spatial_crdt_comparison_decoder import ComparisonDecoder
    assert torch.cuda.device_count()==1 and "RTX 4090" in torch.cuda.get_device_name(0)
    rows=fixture(a.fixture)
    decoder=ComparisonDecoder(HFQwen3VLBackend(str(a.model)),16)
    try:
        def score(row):
            prompt=gate_prompt(f"Locate the {row['goal']}.",row["observed"])
            probs=decoder.score_abcd(GATE_SYSTEM,prompt)
            pred=max(probs,key=probs.get)
            return dict(row,pred=pred,prob=probs[pred],probabilities=probs)
        with ThreadPoolExecutor(max_workers=24) as pool:
            scores=list(pool.map(score,rows))
    finally:
        decoder.close()
    strata={k:[x["prob"] for x in scores if x["split"]=="calibration" and x["pred"]==k] for k in "AB"}
    if any(not v for v in strata.values()):
        raise ValueError("The gate did not produce both A/B calibration classes")
    quantiles={"A":.60,"B":.82}
    thresholds={k:float(np.quantile(strata[k],quantiles[k])) for k in strata}
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    data=dict(version=GATE_VERSION,model=a.model.name, tokenizer_sha256=sha(a.model/"tokenizer.json"),
              fixture=str(a.fixture),fixture_sha256=sha(a.fixture),thresholds=thresholds,
              strata_sizes={k:len(v) for k,v in strata.items()},quantiles=quantiles,scores=scores)
    a.out.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
