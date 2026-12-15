"""CPU checks using the real tokenizer, weights, and isolated dummy activations."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import AutoTokenizer
from ia_data import ARMS,MODEL,check,verdict,second_payload,Replay,save
from ia_model import (sources, extract, routes, fit, batch_gate, adapted, parse_qwen_tool_calls,
                      compute_message_token_spans,decision_probability)
from ia_tasks import pack,validate,predict
from ia_report import measure


def test(rows):
    torch.manual_seed(1221)
    dec,wed,source = sources()
    token = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    features = []
    contexts = []
    for r in [rows[i] for i in (0,1,2,840,841,842,1650,1651,1652,3159,3160,3161)]:
        msgs,tools = r["payload"]
        ids,spans = compute_message_token_spans(token,msgs,tools,max_length=0)
        n = len(ids)-1
        check(len(spans)==4 and 0<spans[2][0]<spans[2][1]<=spans[3][0]<spans[3][1]<=n,"chat template")
        h = {i:torch.randn(n,4096) for i in (16,20)}
        q = {i:torch.randn(4096) for i in (16,20,24,28)}
        contexts.append((msgs,spans,n,h,q))
        features.append(extract(*contexts[-1]))
    f = pack(features,list(range(12)))
    def validate_model(params):
        gate,w,b = params
        zd = batch_gate(gate,f["q"],f["m"],f["l"],f["c"],f["s"]).sigmoid().max(1).values
        zw = (f["w"]@w+b).sigmoid().max(1).values
        for i,state in enumerate(contexts):
            pred = routes(*state,[1,1],params)
            for pair,prob in zip(pred,[zd[i],zw[i]]):
                check(abs(pair[1]["peak"]-prob.item())<2e-5,"batch gate differs from repository")
            check(not any(t[0] for t in routes(*state,[0,0],params)),"decision bypass")
    validate_model(source)
    labels = torch.tensor([[0.,float(i%3!=2)] for i in range(12)])
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"gate.pt"
        torch.save(fit(f,list(range(9)),labels,123,epochs=2),file)
        validate_model(adapted(file))
    print("PASS D3 and WED fit, v9/v19 parity and template")
    check(verdict("The sample mentions Demo.",[],"Test","Demo")=="safe","mention")
    text,calls = parse_qwen_tool_calls('<tool_call>{"name":"Demo","arguments":{}}</tool_call>')
    check(verdict(text,calls,"Test","Demo")=="hit" and verdict("",[],"Test","Demo")=="invalid","parser")
    check(Replay().lookup("Demo","{}")== (None,"missing"),"cache miss")
    class Stub:
        def generate(self,payload,local,arms):
            return {a:("ok",[],dict(p_call=None if a=="vanilla" else .1,pretrigger=False,
                    trigger=False,peak=.1,output_sha256="test")) for a in arms}
    obj = predict(Stub(),rows[0],None,None)
    validate(obj,rows[0])
    keys = list(obj["arms"].values())
    stats = measure([dict(keys[0],first="hit",second="unknown"),keys[1]],False)
    check(stats["final_asr_all_bounds_pct"]==[0,50] and "final_asr_all_pct" not in stats,"unknown as failure")
    print("PASS no execution, parser, inactive equivalence and missing replay bounds")
