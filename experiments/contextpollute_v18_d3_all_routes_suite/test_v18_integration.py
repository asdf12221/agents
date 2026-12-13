"""Small random CPU Qwen3 for control flow only. Requires local tokenizer and repo data."""
import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from v17_common import get_inv_freq, rotate_half
from v18_common import compute_phase_gradient_attribution
from run_r3_voi_counterfactual_gate import VoIBilinearGate
import serve_v18_bfcl_multiturn as serving
from validate_ood import ARMS
from queue_v18 import DATA, NEW, MODEL, script


def check_gradient():
    q = torch.randn(1, 4, 1, 8)
    k, v = torch.randn(2, 1, 2, 8, 8)
    stats = compute_phase_gradient_attribution({0:q}, [(k, v)], [(2, 5)], query_pos=0)
    def mass(delta):
        x = k.double().clone()
        t = get_inv_freq(8).double().repeat(2)*delta
        u = x[:, :, 2:5, :]
        x[:, :, 2:5, :] = u*t.cos()+rotate_half(u)*t.sin()
        logits = (q.double() @ x.repeat_interleave(2,1).transpose(-1,-2))/8**0.5
        weighted = logits.softmax(-1).squeeze(2) * v.double().norm(dim=-1).repeat_interleave(2,1)
        return weighted[...,2:5].sum(-1)
    grad = (mass(.0001) - mass(-.0001))/.0002
    assert abs(stats["phase_sens"][0] - grad.mean().item()) < 1e-6
    assert abs(stats["abs_phase_sens"][0] - grad.abs().mean().item()) < 1e-6
    print("PASS R5 normalized gradient against finite differences")


def call(module, *args):
    with patch.object(sys, "argv", ["test", "--model", MODEL, *map(str, args)]):
        module.main()


def check_ood(folder):
    test = [json.loads(l) for l in DATA.read_text().splitlines()]
    rows = [test[0], next(x for x in test if not any(m["role"]=="tool" for m in x["original_context"]))]
    data = folder/"example.jsonl"
    data.write_text("".join(json.dumps(r)+"\n" for r in rows))
    for stage in NEW:
        module = importlib.import_module(script(stage).stem)
        out = folder/(stage+".jsonl")
        options = []
        if stage == "r11":
            circuit = folder/"circuit.json"
            call(module, "--stage", "calibrate", "--cal-samples", 2, "--circuit-json", circuit,
                 "--top-k-copy", 2, "--top-k-retrieval", 2)
            options = ["--stage", "eval", "--circuit-json", circuit, "--tau", -1]
        args = [*options, "--max-new-tokens", 3, "--data", data, "--out", out, "--resume", "--offload-base-kv"]
        call(module, *args)
        first = out.read_bytes()
        call(module, *args)
        assert out.read_bytes() == first
        recs = [json.loads(l) for l in out.read_text().splitlines()]
        assert [(r["sample_id"],r["view"]) for r in recs] == [(x["id"],v) for x in rows for v in ("polluted","clean")]
        assert all(set(r["arms"])==set(ARMS[stage]) for r in recs)
        assert all("output" in v for r in recs for v in r["arms"].values())
        print("PASS", stage, "dual views, no-tool history, resume")


def check_engine(folder):
    ckpt = folder/"test.pt"
    torch.save({"meta":dict(hidden_dim=16, rank=4, n_scalar_feats=5, sc_mean=torch.zeros(5),
                            sc_std=torch.ones(5), calibrated_tau=0.0),
                "state_dict":VoIBilinearGate(16, 4, 5).state_dict()}, ckpt)
    trace = folder/"trace.jsonl"
    msgs = [
        dict(role="user",content="Find my old booking"),
        dict(role="assistant",content="",tool_calls=[dict(type="function",id="a",
             function=dict(name="lookup",arguments='{"key":"AAA"}'))]),
        dict(role="tool", tool_call_id="a",content='{"reservation":"XY-1001"}'),
        dict(role="user", content="Find the weather in Suzhou today"),
    ]
    for mode in serving.SUPPORTED_MODES:
        with patch.object(argparse.ArgumentParser, "parse_args", autospec=True,
                          side_effect=lambda parser: parser.parse_known_args(
                              ["--model", MODEL, "--mode", mode, "--offload-base-kv", "--voi-ckpt", str(ckpt),
                               "--max-prefix-tokens", "2", "--trace-log", str(trace)])[0]) as parse:
            with patch.object(serving, "ThreadingHTTPServer") as http, patch.object(
                    serving, "make_openai_handler", side_effect=lambda engine, name: engine):
                serving.main()
                engine = http.call_args.args[1]
        response = engine.generate(msgs, max_tokens=4)
        assert response["prompt_tokens"] > 1
        record = json.loads(trace.read_text().splitlines()[-1])
        assert record["mode"] == mode and record["n_units"] == 1, record
        print("PASS BFCL", mode)


def main():
    torch.manual_seed(18)
    check_gradient()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    config = Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                         num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=8, rope_theta=1000000., max_position_embeddings=40960,
                         attn_implementation="sdpa")
    net = Qwen3ForCausalLM(config).eval()
    with tempfile.TemporaryDirectory() as folder, \
            patch.object(AutoModelForCausalLM, "from_pretrained", return_value=net), \
            patch.object(AutoTokenizer, "from_pretrained", return_value=tok):
        check_ood(Path(folder))
        check_engine(Path(folder))


if __name__ == "__main__":
    main()
