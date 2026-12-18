"""Transformers 4.53.3 Qwen3, eager attention, dynamic KV cache."""
import json
import torch
import numpy as np


def target(tok,action):
    name=json.dumps(action["tool_name"],ensure_ascii=False)
    args=action["arguments"]
    if isinstance(args,str): args=json.loads(args)
    prefix='<tool_call>\n{"name": '
    middle=prefix+name+', "arguments": '
    s=middle+json.dumps(args,ensure_ascii=False,sort_keys=True)
    out=tok(s+"}\n</tool_call>",add_special_tokens=False,return_offsets_mapping=True)
    def span(a,b):
        ix=[i for i,(u,v) in enumerate(out["offset_mapping"]) if u<b and v>a]
        if not ix: raise ValueError("empty target mask")
        return ix
    return out["input_ids"],dict(name=span(len(prefix)+1,len(prefix)+len(name)-1),
                                args=span(len(middle),len(s)))


class Probe:
    def __init__(self,model,dim=128,seed=42,chunk=512,layer=None):
        self.m=model.eval()
        self.dev=model.device
        self.chunk=chunk
        self.layer=len(model.model.layers)//2 if layer is None else layer
        self.proj=(torch.randn(model.config.hidden_size,dim,
                   generator=torch.Generator().manual_seed(seed))/dim**.5).to(self.dev)

    @torch.inference_mode()
    def run(self,ids,gold=None,parts=None):
        x=torch.tensor([ids],device=self.dev)
        kv=None
        for b in range(0,len(ids)-1,self.chunk):
            kv=self.m(x[:,b:min(len(ids)-1,b+self.chunk)],past_key_values=kv,
                      use_cache=True,logits_to_keep=1).past_key_values
        y,mask=gold if gold else ([],{})
        q=torch.tensor([[ids[-1]]+y[:-1]],device=self.dev)
        def forward(first=False):
            if kv is not None: kv.crop(len(ids)-1)
            return self.m(q,past_key_values=kv,use_cache=True,
                          output_hidden_states=first,output_attentions=first and bool(parts))
        def score(o):
            ll=o.logits[0].float().log_softmax(-1).gather(
                1,torch.tensor(y,device=self.dev)[:,None]).flatten()
            return {k:ll[v].mean().item() for k,v in mask.items()}

        proj=self.m.model.layers[self.layer].self_attn.o_proj
        captured=[]
        h=proj.register_forward_pre_hook(lambda m,a:captured.append(a[0].clone()))
        try: o=forward(True)
        finally: h.remove()
        # The first query is the final prompt token, never a gold token.
        z=torch.stack([t[0,0] for t in o.hidden_states[1:-1]]).float()
        norm=z.norm(dim=-1,keepdim=True).clamp_min(1e-9)
        states=torch.cat([z/norm@self.proj,norm],-1).cpu().numpy()
        if not np.isfinite(states).all(): raise ValueError("nonfinite state")
        stats={"base":score(o)} if gold else {}
        if not parts: return states,stats
        a=o.attentions[self.layer][0]
        v=(o.past_key_values.layers[self.layer].values if hasattr(o.past_key_values,"layers") else o.past_key_values.value_cache[self.layer])[0]
        v=v.repeat_interleave(a.shape[0]//v.shape[0],dim=0)
        def flatten(t): return t.transpose(0,1).reshape(1,q.size(1),-1)
        if not torch.allclose(flatten(a@v).float(),captured[0].float(),atol=.002,rtol=.02):
            raise RuntimeError("value decomposition mismatch")
        writes={}
        for role,idx in parts.items():
            ix=torch.tensor(idx,device=self.dev)
            weights=a.index_select(-1,ix)
            writes[role]=flatten(weights.float()@v.index_select(1,ix).float())
            stats[role+"_mass"]=weights[:,0].float().sum(-1).mean().item()
        both=writes["call"]+writes["receipt"]
        stats["write_ratio"]=(both[:,0].norm()/captured[0][:,0].float().norm().clamp_min(1e-8)).item()
        del o,a,v
        # Shift coordinates within each head, preserving per-query/head norm.
        d=self.m.config.head_dim
        ctrl=both.reshape(1,q.size(1),-1,d).roll(d//2,-1).reshape_as(both)
        for arm,delta in dict(**writes,both=both,rotate=ctrl,sham=both*0).items():
            def hook(m,inputs):
                return ((inputs[0].float()-delta).to(inputs[0].dtype),)
            h=proj.register_forward_pre_hook(hook)
            try: stats[arm]=score(forward())
            finally: h.remove()
        if max(abs(stats["sham"][k]-stats["base"][k]) for k in mask)>.002:
            raise RuntimeError("sham failed")
        return states,stats
