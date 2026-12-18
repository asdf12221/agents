import torch,numpy as np
from transformers import Qwen3Config,Qwen3ForCausalLM
from probe import Probe


def test():
    torch.manual_seed(19)
    cfg=Qwen3Config(vocab_size=97,hidden_size=32,num_attention_heads=4,num_key_value_heads=2,
                    num_hidden_layers=5,intermediate_size=64,head_dim=8)
    cfg._attn_implementation="eager"
    model=Qwen3ForCausalLM(cfg).eval()
    ids=list(range(1,32))
    gold=([17,18,19,20,21],dict(name=[0,1],args=[2,3,4]))
    probe=Probe(model,chunk=7)
    s,e=probe.run(ids,gold,dict(call=[4,5],receipt=[6,7,8]))
    z,_=probe.run(ids)
    np.testing.assert_allclose(s,z,rtol=.0001,atol=.00001)
    full=model(torch.tensor([ids+gold[0][:-1]])).logits[0,-5:].log_softmax(-1)
    for k,v in gold[1].items():
        np.testing.assert_allclose(e["base"][k],full[v,[gold[0][j] for j in v]].mean().item(),atol=1e-5)
    assert abs(e["base"]["args"]-e["both"]["args"])>1e-7
    assert len(model.model.layers[2].self_attn.o_proj._forward_pre_hooks)==0
    print("PASS: chunked KV, no target leakage, full logits, GQA, sham, intervention, cleanup")

if __name__=="__main__": test()
