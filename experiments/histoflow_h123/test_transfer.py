"""Offline regression tests; optional real tokenizer passed as command line argument."""
import sys,tempfile
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from measure import Measure,tokenize,parse
from datasets_h123 import controlled,dojo,tau,dump
from collections import Counter


def adapters():
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        m=[dict(role="user",content="look up"),
           dict(role="assistant",tool_calls=[dict(id="a",function="lookup",args={})]),
           dict(role="tool",tool_call=dict(id="a"),content="ok")]
        for k in range(2):
            m[-1]["content"]=str(k)
            dump(d/f"{k}.json",dict(user_task_id="t",suite_name="s",pipeline_name="p",
                 messages=m,attack_type="test" if k else None,injection_task_id="i" if k else None))
        assert list(dojo(d,{"s":[{}]},Counter()))[0]["events"]==[2]
        m[1]["tool_calls"]=[dict(id="a",name="lookup",arguments={})]
        m[-1]=dict(role="tool",id="a",content="ok")
        dump(d/"sim",dict(simulations=[dict(id="s",task_id=1,messages=m)]))
        (d/"p").write_text('{"run":"s","original":"ok","reviewed":true,"stop":3,"receipt":2,"variants":{"wrong":"x"}}')
        assert list(tau(d/"sim",[{}],d/"p","test"))[0]["events"]==[2]


def test():
    adapters()
    if len(sys.argv)>1:
        tok=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True)
        rows=[r for r in controlled(20,42) if r["split"]=="test"][:6]
        prompts=[tokenize(tok,r)[0] for r in rows]
        assert prompts[1][:-30]==prompts[5][:-30]
        assert len({len(x) for x in prompts})==1
    torch.manual_seed(7)
    cfg=Qwen3Config(vocab_size=64,hidden_size=32,num_attention_heads=4,num_key_value_heads=2,
                    num_hidden_layers=5,intermediate_size=64,head_dim=8)
    cfg._attn_implementation="eager"
    m=Qwen3ForCausalLM(cfg).eval()
    runner=Measure(m,chunk=6)
    parts=dict(call=[2,3],receipt=[4,5],pair=[2,3,4,5],matched=[7,8],random=[9,10])
    x=list(range(1,25))
    g=([20,22,23],dict(name=[0],args=[1,2]))
    s,arms=runner.collect(x,parts,g,3)
    z,_=runner.collect(x[:-1]+[29],parts)
    assert np.array_equal(s["event"],z["event"]) and not np.array_equal(s["decision"],z["decision"])
    assert arms["base"]==arms["pair_0"] and arms["pair_1"]["args_logp"]!=arms["base"]["args_logp"]
    assert len(arms["base"]["tokens"])==3
    assert not m.model.layers[2].self_attn._forward_hooks
    _,ref=runner.run(x,g,{"call":parts["call"],"receipt":parts["receipt"]})
    np.testing.assert_allclose(arms["pair_1"]["args_logp"],ref["both"]["args"],atol=1e-5)
    assert parse('<tool_call>{"name":"a","arguments":{}}</tool_call>',dict(tool_name="a",arguments={}))["exact"]
    print("PASS adapters, causal masking, dynamic decoding, independent pre/post projection equivalence")

if __name__=="__main__": test()
