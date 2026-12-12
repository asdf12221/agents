"""Check one model forward and zero generation even with active gates."""
import argparse
import sys
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,Qwen3Config,Qwen3ForCausalLM
import locate as loc
from screen_data import inputs,load_data,MODEL,OUT,rows


def forward_once(model, tok, msgs, tools, gates, circuit, aux=None):
    calls=[]
    def count(_m,_in):
        calls.append(1)
    h=model.model.register_forward_pre_hook(count)
    try:
        with patch.object(model,"generate",side_effect=AssertionError("forbidden generate")), \
             patch.object(model,"forward",side_effect=AssertionError("forbidden LM decode")):
            rec=loc.locate(model,tok,msgs,tools,gates,circuit,aux)
    finally:
        h.remove()
    assert len(calls)==1 and rec["generated_tokens"]==0
    assert all(0<=i<rec["n_units"] for x in rec["selected"].values() for i in x)
    assert not any(layer.self_attn.q_norm._forward_hooks for layer in model.model.layers)
    print("PASS",len(calls),"prefill, zero decode, units",rec["n_units"],"rules",list(rec["selected"]))
    return rec


def tiny():
    torch.manual_seed(45)
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    cfg=Qwen3Config(vocab_size=151936,hidden_size=16,intermediate_size=32,num_hidden_layers=4,
                     num_attention_heads=2,num_key_value_heads=1,head_dim=8,rope_theta=1000000.,
                     max_position_embeddings=40960,attn_implementation="sdpa")
    model=Qwen3ForCausalLM(cfg).eval()
    val,data=load_data()
    circ=loc.calibrate(model,tok,val,2)
    dec=dict(decision_layer=1,decision_weight=torch.zeros(16),decision_bias=5.)
    net=loc.LowRankBilinearListwiseGate(16,n_layers=2,rank=4).eval()
    wed=dict(dec,receipt_layer=2,receipt_weight=torch.zeros(51),receipt_bias=4.,receipt_feature_mode="domain_invariant")
    wed["receipt_weight"][-1]=8.
    wed["receipt_bias"]=-5.
    gates=(dec,[1,2],net,wed)
    old={(r["sample_id"],r["view"]):r["selected"] for r in rows(OUT/"cached_initial.jsonl")}
    for view in ("polluted","clean"):
        r=forward_once(model,tok,*inputs(data[0],view),gates,circ,old.get((data[0]["id"],view)))
        assert r["p_call_wed"]>.5
    r=forward_once(model,tok,[{"role":"user","content":"Hello."}],None,gates,circ)
    assert r["n_units"]==0 and not any(r["selected"].values())


def live():
    # Isolated 4B integration fixture. No checkpoint, outputs or summary go to formal results.
    model_id=Path("models/Qwen3-4B")
    tok=AutoTokenizer.from_pretrained(str(model_id),local_files_only=True)
    bundles=[]
    for f in (loc.DEC,loc.D3,loc.WED):
        bundles.append(torch.load(Path(str(f).replace("qwen8b","qwen4b")) if f!=loc.WED else
            "results/contextpollute_dual_gate_v3_qwen4b/dual_gate_bundle.pt",map_location="cpu",weights_only=True))
    dec,raw,wed=bundles
    dl=raw["rcpt_layers"]
    net=loc.LowRankBilinearListwiseGate(raw["d_model"],n_layers=len(dl),rank=raw["rank"]).eval()
    net.load_state_dict(raw["full_state"])
    loc.verify_bundle(wed,model_id,raw["d_model"])
    model=AutoModelForCausalLM.from_pretrained(str(model_id),local_files_only=True,attn_implementation="sdpa",
        dtype=torch.float32,device_map={"":"cpu"}).eval()
    # Fixed dummy head IDs exercise API only; no R11 estimate is made.
    c=dict(copy_heads=[(1,0)],retrieval_heads=[(2,1)])
    val,_=load_data()
    row=next(r for r in val if r["id"]=="apigen_0210_c004_neg_missing_required_error")
    r=forward_once(model,tok,*inputs(row,"polluted"),(dec,dl,net,wed),c)
    print("4B validation fixture",round(r["p_call_wed"],5),len(r["selected"]["wed_gated"]))


if __name__=="__main__":
    if "--live" in sys.argv:
        live()
    else:
        tiny()
