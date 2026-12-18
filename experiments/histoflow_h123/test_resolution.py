"""CPU regression, no downloads, no pretrained weights required."""
import copy
import sys
import tempfile
from pathlib import Path
import numpy as np
from design import dump
from resolution_data import generate,validate
from resolution_analysis import analyze


def synthetic():
    rng=np.random.default_rng(91)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        n=15
        data=list(generate(n,731,[0]))
        for i in range(0,len(data),8): validate(data[i:i+8])
        broken=copy.deepcopy(data[:8])
        broken[3]["messages"][-1]["content"]="changed"
        try: validate(broken)
        except ValueError: pass
        else: raise AssertionError("failed to catch query edits")
        selected=sorted(set(r["group"] for r in data))
        dump(root/"manifest.json",dict(args={"audit":False},count=len(data),
             design=dict(n=n,loads=[0]),selected=selected))
        for j,r in enumerate(data):
            # Plant a pure last-source preference and perfect repair only on the rival arm.
            fail=r["condition"]=="conflict" and r["side"]==0
            def value(error):
                return dict(choice="foil" if error else "correct",exact=int(not error),
                            margin=-2.0 if error else 2.0,hit_limit=False)
            r["arms"]={arm:value(fail and arm!="rival")
                       for arm in ("base","rival","trusted","matched","rotate","sham")}
            dump(root/f"{j:06d}.json",r)
            z=dict(decision=rng.normal(size=(6,9)))
            for pos in ("value","decision"):
                for arm in ("trusted","matched","rival"):
                    for field in ("mass","norm"):
                        z[pos+"_"+arm+"_"+field]=rng.uniform(.001,1,size=7)
            np.savez(root/f"{j:06d}.npz",**z)
        r=analyze(root)
        assert r["same_history_switch"]["counts"]=={"always_last":n}
        assert r["all"]["conflict_minus_missing"]["excess_error"]["mean"]==.5
        assert r["interventions"]["conflict"]["rival"]["n_01"]==n
        assert r["diagnostics"]["probes"]["position"]["auc"]>.99
        assert len(r["diagnostics"]["predictions"])==30
        dump(root/"report.json",r)


def model_test():
    import torch
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from resolution_run import Runner
    torch.manual_seed(15)
    cfg=Qwen3Config(vocab_size=96,hidden_size=32,num_key_value_heads=2,num_attention_heads=4,
                   head_dim=8,num_hidden_layers=5,intermediate_size=64)
    cfg._attn_implementation="eager"
    m=Qwen3ForCausalLM(cfg).eval()
    runner=Runner(m,chunk=8)
    ids=list(range(1,27))
    src={"trusted":[2,3],"rival":[6,7],"matched":[11,12]}
    a,w=runner.run_switch(ids,src,([31,32],40,41),set(),3,True)
    b,v=runner.run_switch(ids,src,([33,34],41,40),set(),3,False)
    for k in a:
        if k.startswith("decision"): np.testing.assert_allclose(a[k],b[k],atol=1e-6)
    assert w["base"]["tokens"]==v["base"]["tokens"] and w["base"]==w["sham"]
    assert w["rival"]["margin"]!=w["matched"]["margin"]
    assert not m.model.layers[2].self_attn._forward_hooks
    with torch.inference_mode():
        logits=m(torch.tensor([ids+[31,32]])).logits[0,-1]
        np.testing.assert_allclose(w["base"]["margin"],(logits[40]-logits[41]).item(),atol=1e-5)
        seq=ids[:]
        for token in w["base"]["tokens"]:
            assert token==m(torch.tensor([seq])).logits[0,-1].argmax().item()
            seq.append(token)


if __name__=="__main__":
    synthetic()
    model_test()
    print("PASS: design invariants, recency, rescue, group splits, cache reset, leakage, sham, full logits")
