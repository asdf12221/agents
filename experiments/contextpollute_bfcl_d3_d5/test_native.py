"""CPU regression checks with real gate files. All mock calls use temporary directories."""
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile
import threading
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn
from transformers import AutoTokenizer
import native as q
import d3_model as d
from d3_rope_unified import load_d3_gate_bundle
from run_wed_locator_plus_d5 import apply_d5_rope_inplace


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Identity() for _ in range(25))
        self.param = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, past_key_values, use_cache):
        x = (input_ids.float().unsqueeze(-1) % 97).expand(-1, -1, 4096)
        for i in (16, 20, 24):
            self.layers[i](x)
        return NS(past_key_values=[])


def gates(tmp):
    model = nn.Module()
    model.model = Body()
    model.config = NS(max_position_embeddings=40960, hidden_size=4096, rope_theta=1e6)
    tok = AutoTokenizer.from_pretrained(q.MODEL, local_files_only=True)
    runner = d.FrozenD3(model, tok, tmp)
    messages = [dict(role="system", content="Test"), dict(role="user", content=" a" * 4100),
                dict(role="assistant", content="search"), dict(role="tool", content="item"),
                dict(role="user", content="lookup")]
    ids, spans = d.compute_message_token_spans(tok, messages, None, max_length=0)
    assert 4096 < len(ids) < 8192
    cache, last, selected, meta = runner.prefill(messages, None, 256)
    features = (torch.tensor(ids).float()[:,None] % 97).expand(-1,4096)
    gate = load_d3_gate_bundle(d.D3)["full_gate"]
    scores = d.score_units_d3(messages, spans, len(ids)-1, [features[:-1]]*2, gate,
                              d.build_atomic_tool_turns, hq_list=[features[-1]]*2)
    p = torch.sigmoid(nn.functional.normalize(features[-1],dim=-1) @ runner.w + runner.b).item()
    assert scores and scores == meta["scores"] and p == meta["p_call"] and last == ids[-1]
    assert selected == (d.select_d3_units(scores) if p >= .5 else [])
    assert all(not layer._forward_pre_hooks for layer in runner.modules.values())
    # Inspect the cache as passed to greedy decoding. No actual generation in this test.
    base = [(torch.randn(1,2,8,16), torch.randn(1,2,8,16)) for _ in range(8)]
    expected = d.clone_kv_to_device(base, torch.device("cpu"))
    regions = [((1,4), .77), ((5,6), .92)]
    apply_d5_rope_inplace(expected, regions)
    def verify(model, tokenizer, last_id, kv, max_new_tokens):
        for orig, ref, actual in zip(base, expected, kv):
            assert torch.equal(actual[0], ref[0]) and torch.equal(actual[1], orig[1])
        assert not torch.equal(base[-1][0], kv[-1][0])
        return "checked"
    with patch.object(d, "greedy_decode_from_kv", verify):
        assert runner.decode(base, last, regions, q.MODE, 256) == "checked"
    with patch.object(d, "compute_message_token_spans", return_value=([1]*40705,spans)):
        try:
            runner.prefill(messages,None,256)
        except ValueError as e:
            assert "window exceeded" in str(e)
        else:
            raise AssertionError("Expected native guard")
    assert q.read(tmp/"overlength.json")["prompt_tokens"] == 40705
    print("PASS frozen D3 v9 features, two-chunk hooks, D5, native window guard")


def transport(tmp):
    class TestEngine:
        def generate(self, messages, tools, max_tokens):
            row = dict(mode=q.MODE, triggered=0, p_call=.1, selected=[], prompt_tokens=2)
            with (tmp/"trace.jsonl").open("a") as f:
                f.write(json.dumps(row)+"\n")
            return dict(content="Please clarify.", tool_calls=[], **row)
    srv = d.ThreadingHTTPServer(("127.0.0.1",0),d.make_openai_handler(TestEngine(),q.BFCL_ID[:-3]))
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    env = dict(os.environ, BFCL_PROJECT_ROOT=str(tmp), OPENAI_BASE_URL=f"http://127.0.0.1:{srv.server_port}/v1")
    q.save(tmp/"test_case_ids_to_generate.json",{cat:[cat+"_0"] for cat in q.CATS})
    try:
        cmd = [q.BF, q.HERE/"bfcl_d3.py","generate","--model",q.BFCL_ID,"--num-threads","1","--run-ids"]
        sp.run(cmd,check=True,env=env,timeout=160)
    finally:
        srv.shutdown()
        srv.server_close()
    for c in q.CATS:
        assert q.audit(tmp, c)["n"] == 1
    # An uncommitted retry must not affect the other completed dialogs.
    with (tmp/"attempts.jsonl").open("a") as f:
        f.write(json.dumps(dict(id=q.CATS[0]+"_1",offset=(tmp/"trace.jsonl").stat().st_size))+"\n")
    with (tmp/"trace.jsonl").open("a") as f:
        f.write('{"prompt_tokens":999}\n')
    assert q.audit(tmp,q.CATS[0])["n"] == 1
    print("PASS four official BFCL IDs, local transport, attempt recovery")


if __name__ == "__main__":
    for test in (gates, transport):
        with tempfile.TemporaryDirectory() as path:
            test(Path(path))
