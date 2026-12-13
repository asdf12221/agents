"""Offline model and evaluator tests using a small Qwen3 and a synthetic gate."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoModelForCausalLM

import run_wed_locator_plus_d5 as v19
import serve_v19_wed_d5_bfcl_mt as mt

D = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(D/"contextpollute_dual_gate_v3"))
sys.path.insert(0, str(D/"contextpollute_v9_d3_rope"))
from run_contextpollute_gated_eval import load_official_metrics, parse_action_compat
from d3_rope_unified import apply_d5_rope_time_shift_inplace

MODEL = "models/Qwen3-8B"
ROOT = Path("third_party/Contextpollute")
DATA = ROOT/"data/test_ood_600.jsonl"


def check_metrics():
    r=json.loads(next(DATA.open()))
    a=r["gold_action"]
    correct="<tool_call>"+json.dumps({"name":a["tool_name"],"arguments":a["arguments"]})+"</tool_call>"
    m=load_official_metrics(ROOT)
    for s,ok in [(correct,True),("Need more information.",False)]:
        score=v19.evaluate_prediction(m,r,s,parse_action_compat)
        assert score["behavior_correct"]==ok and score["output"]==s
    h,w=torch.randn(2,2560)
    p=v19.decision_probability(h,w,.1)
    assert abs(v19.decision_probability(13*h,w,.1)-p)<1e-6
    assert v19.paired_bootstrap([0,1],[1,0],["one","one"])==(0.,0.,0.)
    print("PASS gold_action, official parser, normalization and paired seed bootstrap")


def check_d5():
    kv=[(torch.randn(1,2,24,16),torch.randn(1,2,24,16)) for _ in range(12)]
    ref=[(k.clone(),v.clone()) for k,v in kv]
    spans=[((2,6),.75),((8,11),.58)]
    apply_d5_rope_time_shift_inplace(ref,spans,delta_pos=-4096.)
    v19.apply_d5_rope_inplace(kv,spans)
    for (k,v),(kr,vr) in zip(kv,ref):
        assert torch.allclose(k,kr,atol=1e-6) and torch.equal(v,vr)
    print("PASS D5 vs v9, per-unit probabilities and unchanged values")


def check_model(folder):
    cfg=Qwen3Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                    num_attention_heads=2,num_key_value_heads=1,head_dim=8,rope_theta=1000000.,
                    max_position_embeddings=40960,attn_implementation="sdpa")
    tiny=Qwen3ForCausalLM(cfg).eval()
    ckpt=folder/"bundle.pt"
    # rel_pos is the last input feature. Force a selection to exercise every intervention.
    params=dict(version="v3",decision_layer=2,receipt_layer=1,decision_weight=torch.zeros(16),decision_bias=6.,
                receipt_weight=torch.zeros(51),receipt_bias=-4.,receipt_feature_mode="domain_invariant",
                summary=dict(model=MODEL,data="val.jsonl",n_samples_used=1121,n_skipped_long=0))
    params["receipt_weight"][-1]=6
    torch.save(params,ckpt)
    out=folder/"test.jsonl"
    base=["test","--model",MODEL,"--bundle",str(ckpt),"--max-new-tokens","3","--cpu-pilot","--offload-base-kv"]
    args=base+["--data",str(DATA),"--out",str(out),"--max-samples","1","--resume"]
    with patch.object(AutoModelForCausalLM,"from_pretrained",return_value=tiny):
        with patch.object(sys,"argv",args):
            v19.main()
            original=out.read_bytes()
            v19.main()
            assert out.read_bytes()==original
        rows=[json.loads(s) for s in out.read_text().splitlines()]
        assert [r["view"] for r in rows]==["polluted","clean"]
        assert all(set(r["arms"])==set(v19.ARMS) for r in rows)
        assert rows[0]["selected"] and all(rows[0]["arms"][a]["triggered"]==1 for a in v19.ARMS[1:])
        assert not tiny.model.layers[1].mlp._forward_pre_hooks
        print("PASS five OOD arms, dual views, real Qwen tokenizer, activation, hook cleanup and resume")
        msgs=[dict(role="user",content="Retrieve a reservation."),
              dict(role="assistant",content="",tool_calls=[dict(type="function",id="a",function=dict(
                  name="lookup",arguments='{"key":"abc"}'))]),
              dict(role="tool",tool_call_id="a",content='{"id":"abc"}'),
              dict(role="user",content="Find today's weather in Suzhou.")]
        for mode in v19.ARMS[:4]:
            with patch.object(sys,"argv",base+["--mode",mode]), patch.object(mt,"ThreadingHTTPServer") as http, \
                    patch.object(mt,"make_openai_handler",side_effect=lambda engine,name:engine):
                mt.main()
                engine=http.call_args.args[1]
            resp=engine.generate(msgs,max_tokens=3)
            assert resp["triggered"]==int(mode!="vanilla"), (mode,resp["n_units"])
            print("PASS BFCL",mode)


if __name__ == "__main__":
    torch.manual_seed(19)
    check_metrics()
    check_d5()
    with TemporaryDirectory() as folder:
        check_model(Path(folder))
