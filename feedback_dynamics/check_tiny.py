"""Optional offline integration test with local tiny Qwen3 weights and a native tokenizer."""
import json
import sys
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer

from .hypotheses import run_hypothesis_suite_on_obs
from .trajectory import trace_sublayers
from .report import summarize_study2_hypotheses
from controlprobe.design import prepare, CELLS
from retention.observe import prepare as prefix
from recovery.intervene import observe
from pollution_run import Context
from binding_screen import model_for


@torch.inference_mode()
def check(path):
    args = SimpleNamespace(study="gain", part="track", chunk=512, limit=31,
                           gap=6, seed=2051101, protocol="shared")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ctx = Context(model_for(path, "cpu"), tok, args)
    cut, data, *_ = prepare(tok, args, 0, ctx.model.config.max_position_embeddings)
    ab = data[("back", *CELLS[0])]
    for row in ab:
        prefix(tok, row, "shared")
    ctx.start(ab[0][1], cut)
    pair = observe(ctx, ab, 3)
    rec = dict(layout="back", eligible=True, meta=ab[0][0], base=[x.r for x in pair], hypotheses=[])
    for side, obs in enumerate(pair):
        tr = trace_sublayers(obs, side)
        assert tr["accounting_error"] < 1e-4
        suite = run_hypothesis_suite_on_obs(obs, side, decode=True)
        assert suite["head_anatomy"]["max_recon_err"] < 1e-4
        assert "full_choice" in suite["arms"]["toward_gold"]
        assert abs(suite["arms"]["zero_D"]["D_mid"]) < 1e-4
        rec["hypotheses"].append(suite)
    json.dumps(rec, allow_nan=False)
    assert summarize_study2_hypotheses([rec], {}, {})["n_requests"] == 2
    print("PASS forced prefix, both directions, all arms, hooks and suffix decoding")


if __name__ == "__main__":
    check(sys.argv[1])
