"""Frozen decoder measurements and free-running, per-step write ablations."""
import argparse,json,re,random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from design import digest,dump,file_hash
from datasets_h123 import lines,load
from probe import Probe,target


def tokenize(tok,r):
    def render(m):
        return tok.apply_chat_template(m,tools=r["tools"],tokenize=False,
                                       enable_thinking=False,add_generation_prompt=True)
    m=r["messages"]
    s=render(m)
    e=tok(s,return_offsets_mapping=True,add_special_tokens=False)
    offsets=e["offset_mapping"]
    def span(i):
        tag="RECEIPT_LOCATOR_b9283"
        t=render(m[:i]+[dict(m[i],content=tag)]+m[i+1:])
        if t.count(tag)!=1 or t.replace(tag,m[i]["content"])!=s:
            raise ValueError("template changed receipt")
        a=t.index(tag); b=a+len(m[i]["content"])
        l=s.rfind("<tool_call>",0,a); u=s.find("</tool_call>",l,a)
        if l<0 or u<l: raise ValueError("missing ChatML call")
        def inside(x,y):
            ix=[j for j,(v,w) in enumerate(offsets) if x<=v<w<=y]
            if not ix: raise ValueError("empty span")
            return ix
        start=s.rfind("<tool_response>",u,a)
        end=s.find("</tool_response>",b)
        if start<0 or end<0: raise ValueError("missing ChatML receipt")
        return inside(l,u+len("</tool_call>")),inside(start,end+len("</tool_response>"))
    parts={"call":[],"receipt":[]}
    for i in r["events"]:
        c,v=span(i); parts["call"]+=c; parts["receipt"]+=v
    if r["events"]:
        parts["pair"]=parts["call"]+parts["receipt"]
        options=[i for i in range(1,len(m)) if m[i]["role"]=="tool" and i not in r["events"]
                 and len(m[i-1].get("tool_calls") or [])==1 and m[i]["content"]]
        if options:
            i=random.Random(digest(r["key"])).choice(options)
            c,v=span(i); parts["random"]=c+v
        if "matched" in r:
            c,v=span(r["matched"]); parts["matched"]=c+v
    return e["input_ids"],parts


def contribution(module,weights,cache,layer,index):
    v=cache.layers[layer].values if hasattr(cache,"layers") else cache.value_cache[layer]
    ix=torch.as_tensor(index,device=v.device)
    a=weights.index_select(-1,ix)
    b=v.index_select(-2,ix).repeat_interleave(a.shape[1]//v.shape[1],dim=1)
    vec=(a.float()@b.float()).transpose(1,2).flatten(2)
    return F.linear(vec.to(v.dtype),module.o_proj.weight),a.float().sum(-1).mean()


def parse(text,gold):
    if not gold: return {}
    try:
        pieces=re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>",text,re.S)
        obj=json.loads(pieces[0] if len(pieces)==1 else text)
        name=obj["name"]==gold["tool_name"]
        args=gold["arguments"]
        args=json.loads(args) if isinstance(args,str) else args
        ok=obj["arguments"]==args
        return dict(tool=int(name),args=int(ok),exact=int(name and ok))
    except (KeyError,ValueError,TypeError,IndexError):
        return dict(tool=0,args=0,exact=0)


class Measure(Probe):
    def features(self,z):
        x=torch.stack(z).float()
        return torch.cat([F.normalize(x)@self.proj,x.norm(dim=-1,keepdim=True)],1).cpu().numpy()

    @torch.inference_mode()
    def collect(self,ids,parts,gold=None,decode=0,eos=(),baseline_only=False):
        kv=None
        event=[]
        marks=set(parts.get("receipt",[]))
        for i in range(0,len(ids)-1,self.chunk):
            seq=ids[i:min(i+self.chunk,len(ids)-1)]
            take=[j for j in range(len(seq)) if j+i in marks]
            out=self.m(torch.tensor([seq],device=self.dev),use_cache=True,
                       past_key_values=kv,output_hidden_states=bool(take),logits_to_keep=1)
            kv=out.past_key_values
            if take:
                event.append(torch.stack([z[0,take].float().sum(0) for z in out.hidden_states[1:-1]]))
            del out
        def forward(seq,first=False):
            return self.m(torch.tensor([seq],device=self.dev),past_key_values=kv,
                          use_cache=True,output_attentions=True,output_hidden_states=first)
        base=forward([ids[-1]],True)
        states={"decision":self.features([z[0,0] for z in base.hidden_states[1:-1]])}
        if marks:
            states["event"]=self.features(list(sum(event)/len(marks)))
            writes=[]; mass=[]; ratio=[]
            for j,a in enumerate(base.attentions):
                layer=self.m.model.layers[j].self_attn
                w,p=contribution(layer,a,kv,j,parts["pair"])
                writes.append(w[0,0]); mass.append(p)
                ratio.append(w.float().norm()/base.hidden_states[j][0,0].float().norm().clamp_min(1e-9))
            states.update(write=self.features(writes),mass=torch.stack(mass).cpu().numpy(),
                          ratio=torch.stack(ratio).cpu().numpy())
        del base
        layer=self.m.model.layers[self.layer].self_attn
        def trial(arm,strength):
            kv.crop(len(ids)-1)
            def hook(module,inputs,outputs):
                value,a=outputs
                ix=parts["pair" if arm=="rotate" else arm]
                w,_=contribution(module,a,kv,self.layer,ix)
                if arm=="rotate": w=w.roll(w.shape[-1]//2,-1)
                return value-strength*w,a
            h=layer.register_forward_hook(hook) if arm!="base" else None
            result={}
            try:
                if gold:
                    y,masks=gold
                    logits=forward([ids[-1]]+y[:-1]).logits[0].float()
                    ll=logits.log_softmax(-1).gather(1,torch.tensor(y,device=self.dev)[:,None])[:,0]
                    result.update({k+"_logp":ll[ix].mean().item() for k,ix in masks.items()})
                    kv.crop(len(ids)-1)
                tokens=[]
                for _ in range(decode):
                    token=forward([tokens[-1] if tokens else ids[-1]]).logits[0,-1].argmax().item()
                    if token in eos: break
                    tokens.append(token)
                result["tokens"]=tokens
            finally:
                if h: h.remove()
            return result
        arms={}
        if decode or gold:
            arms["base"]=trial("base",0.)
            if marks and not baseline_only:
                for name in ("call","receipt","rotate","matched","random"):
                    if name in parts or name=="rotate": arms[name]=trial(name,1.)
                for dose in (0,.25,.5,.75,1.,1.25):
                    arms[f"pair_{dose:g}"]=trial("pair",dose)
                if arms["base"]!=arms["pair_0"]: raise RuntimeError("zero intervention changed outputs")
        return states,arms


def main():
    p=argparse.ArgumentParser()
    p.add_argument("input"); p.add_argument("out")
    p.add_argument("--model",default="models/Qwen3-8B")
    p.add_argument("--device",default="cuda")
    p.add_argument("--baseline-only",action="store_true",help="decode base only for all test groups")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--h3",type=int,default=0,help="number of independent test groups")
    p.add_argument("--decode",type=int,default=96)
    p.add_argument("--chunk",type=int,default=512)
    p.add_argument("--layer",type=int); p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    root=Path(a.out); root.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,use_fast=True)
    rows=list(lines(a.input))
    groups=sorted({r["group"] for r in rows if r["split"]=="test"},key=lambda g:digest((a.seed,g)))
    if a.baseline_only and (a.h3 or not a.decode): p.error("baseline-only requires decode > 0 and h3=0")
    selected=set(groups if a.baseline_only else groups[:a.h3])
    manifest=dict(args=vars(a),count=len(rows),data=file_hash(a.input),template=digest(tok.chat_template),
                  codes=[file_hash(Path(__file__).with_name(x+".py")) for x in ("measure","probe","datasets_h123")])
    path=root/"manifest.json"
    if path.exists() and load(path)!=manifest: raise ValueError("new configuration requires new directory")
    dump(path,manifest)
    if not a.audit:
        model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,attn_implementation="eager",
              torch_dtype=torch.float32 if a.device=="cpu" else torch.bfloat16).to(a.device)
        runner=Measure(model,seed=a.seed,chunk=a.chunk,layer=a.layer)
    lens={}
    for i,r in enumerate(rows):
        f=root/f"{i:06d}.json"
        if f.exists(): length=load(f)["length"]
        else:
            ids,parts=tokenize(tok,r); length=len(ids)
            meta={k:v for k,v in r.items() if k not in ("messages","tools","gold")}
            meta.update(length=length,arms={},prompt=digest(ids))
            if not a.audit:
                active=r["group"] in selected
                gold=target(tok,r["gold"]) if active and r["gold"] else None
                if length+max(a.decode if active else 0,len(gold[0]) if gold else 0)>model.config.max_position_embeddings:
                    raise ValueError("context overflow")
                st,arms=runner.collect(ids,parts,gold,a.decode if active else 0,
                                       {tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")},baseline_only=a.baseline_only)
                if gold and r["events"] and not a.baseline_only:
                    drop={j for i in r["events"] for j in (i-1,i)}
                    reduced=dict(r,messages=[m for j,m in enumerate(r["messages"]) if j not in drop],events=[])
                    shorter,_=tokenize(tok,reduced)
                    _,removed=runner.collect(shorter,{},gold)
                    arms["removed"]=removed["base"]
                for arm,v in arms.items():
                    v["text"]=tok.decode(v.pop("tokens"),skip_special_tokens=False)
                    if a.decode and arm!="removed": v.update(parse(v["text"],r["gold"]))
                meta["arms"]=arms
                np.savez_compressed(f.with_suffix(".npz"),**st)
            dump(f,meta)
        if r["dataset"] in ("controlled","factorial") and lens.setdefault(r["key"],length)!=length:
            raise ValueError("unmatched token lengths")
        if i%50==0: print(i,len(rows),flush=True)
    print("done",len(rows))

if __name__=="__main__": main()
