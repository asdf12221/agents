"""Measure pre-response states, source competition, free behavior and causal source ablations."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets_h123 import lines,load
from design import digest,dump,file_hash
from resolution_data import validate
from measure import Measure,tokenize,contribution,parse


def prepare(tok,r):
    ids,parts=tokenize(tok,r)
    _,trusted=tokenize(tok,dict(r,events=[r["trusted"]]))
    src={"rival":parts["pair"],"trusted":trusted["pair"],"matched":parts["matched"]}
    if len(set(sum(src.values(),[])))!=sum(map(len,src.values())): raise ValueError("overlapping spans")
    def token_ids(v):
        return tok.encode('<tool_call>\n{"name": "submit", "arguments": {"code": "'+v+'"}}\n</tool_call>',
                          add_special_tokens=False)
    a,b=token_ids(r["gold"]["arguments"]["code"]),token_ids(r["foil"])
    changed=[i for i,(u,v) in enumerate(zip(a,b)) if u!=v]
    if len(a)!=len(b) or len(changed)!=1: raise ValueError("need a one-token contrast")
    j=changed[0]
    return ids,src,(a[:j],a[j],b[j])


def classify(text,r):
    gold=r["gold"]
    if parse(text,gold)["exact"]: return "correct"
    foil=dict(tool_name="submit",arguments={"code":r["foil"]})
    if parse(text,foil)["exact"]: return "foil"
    return "other"


class Runner(Measure):
    @torch.inference_mode()
    def run_switch(self,ids,src,answer,eos,limit,intervene):
        kv=None
        for i in range(0,len(ids)-1,self.chunk):
            x=ids[i:min(len(ids)-1,i+self.chunk)]
            kv=self.m(torch.tensor([x],device=self.dev),past_key_values=kv,use_cache=True,
                      logits_to_keep=1).past_key_values
        prefix,good,bad=answer
        def forward(seq,trace=False):
            return self.m(torch.tensor([seq],device=self.dev),past_key_values=kv,
                          output_hidden_states=trace,output_attentions=True,use_cache=True)
        # No gold value is included. Slice exactly the causal final prompt position.
        states={}
        def observe(o,pos,name):
            states[name]=self.features([h[0,pos] for h in o.hidden_states[1:-1]])
            for which,idx in src.items():
                mass=[]; norm=[]
                for j,a in enumerate(o.attentions):
                    w,m=contribution(self.m.model.layers[j].self_attn,a[:,:,pos:pos+1],kv,j,idx)
                    mass.append(m)
                    norm.append(w.float().norm()/o.hidden_states[j][0,pos].float().norm().clamp_min(1e-9))
                states[name+"_"+which+"_mass"]=torch.stack(mass).cpu().numpy()
                states[name+"_"+which+"_norm"]=torch.stack(norm).cpu().numpy()
        def reset():
            kv.crop(len(ids)-1)
        def trial(arm):
            reset()
            def change(mod,args,out):
                value,attention=out
                index=src["rival" if arm in ("rotate","sham") else arm]
                write,_=contribution(mod,attention,kv,self.layer,index)
                if arm=="rotate": write=write.roll(write.shape[-1]//2,-1)
                if arm=="sham": write=write*0
                return value-write,attention
            layer=self.m.model.layers[self.layer].self_attn
            h=layer.register_forward_hook(change) if arm!="base" else None
            try:
                o=forward([ids[-1]]+prefix,arm=="base")
                if arm=="base":
                    observe(o,0,"decision")
                    observe(o,len(prefix),"value")
                logits=o.logits[0,-1].float()
                margin=(logits[good]-logits[bad]).item()
                del o,logits
                # Free decoding starts over from the untouched prompt KV prefix.
                reset()
                tokens=[]
                for _ in range(limit):
                    token=forward([tokens[-1] if tokens else ids[-1]]).logits[0,-1].argmax().item()
                    if token in eos: break
                    tokens.append(token)
                return dict(tokens=tokens,margin=margin)
            finally:
                if h: h.remove()
        arms={"base":trial("base")}
        if intervene:
            for arm in ("sham","rival","matched","rotate","trusted"): arms[arm]=trial(arm)
            if arms["base"]!=arms["sham"]: raise ValueError("sham changed outputs")
        if not all(np.isfinite(x).all() for x in states.values()): raise ValueError("nonfinite features")
        return states,arms


def main():
    p=argparse.ArgumentParser()
    p.add_argument("input");p.add_argument("out")
    p.add_argument("--model",default="models/Qwen3-1.7B")
    p.add_argument("--device",default="cuda")
    p.add_argument("--chunk",type=int,default=512)
    p.add_argument("--decode",type=int,default=64)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--layer",type=int,help="zero-based intervention layer, default midpoint")
    p.add_argument("--h3",type=int,default=0,help="number of complete groups for intervention")
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    if min(a.chunk,a.decode)<1 or a.h3<0: p.error("invalid count")
    root=Path(a.out); root.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,use_fast=True)
    meta=load(a.input+".audit.json")
    if file_hash(a.input)!=meta["sha256"]: raise ValueError("input checksum mismatch")
    selected=sorted({r["group"] for r in lines(a.input)},key=lambda g:digest((a.seed,g)))[:a.h3]
    manifest=dict(args=vars(a),count=sum(meta["counts"].values()),design=meta,selected=selected,
                  template=digest(tok.chat_template),hf=transformers.__version__,torch=str(torch.__version__),
                  code={k:file_hash(Path(__file__).with_name(k+".py")) for k in
                        ("resolution_data","resolution_run","datasets_h123","measure","probe","design")})
    if not a.audit:
        model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,attn_implementation="eager",
                  torch_dtype=torch.float32 if a.device=="cpu" else torch.bfloat16).to(a.device)
        runner=Runner(model,seed=a.seed,chunk=a.chunk,layer=a.layer)
        if not 0<=runner.layer<len(model.model.layers): p.error("bad layer")
        manifest.update(layer=runner.layer,layers=len(model.model.layers))
    path=root/"manifest.json"
    if path.exists() and load(path)!=manifest: raise ValueError("changed run, use another output directory")
    dump(path,manifest)
    block=[]; lengths=set(); spans=set(); count=0
    for i,r in enumerate(lines(a.input)):
        block.append(r); count+=1
        f=root/f"{i:06d}.json"
        if f.exists() and (a.audit or f.with_suffix(".npz").exists()):
            row=load(f)
        else:
            ids,src,answer=prepare(tok,r)
            row={k:v for k,v in r.items() if k not in ("messages","tools","gold","foil")}
            row.update(arms={},length=len(ids),prompt=digest(ids),sizes=list(map(len,src.values())))
            if not a.audit:
                if len(ids)+max(a.decode,len(answer[0]))>model.config.max_position_embeddings:
                    raise ValueError("context overflow")
                st,arms=runner.run_switch(ids,src,answer,{tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")},
                                          a.decode,r["group"] in selected)
                for arm,v in arms.items():
                    tokens=v.pop("tokens")
                    text=tok.decode(tokens,skip_special_tokens=False)
                    label=classify(text,r)
                    v.update(text=text,choice=label,exact=int(label=="correct"),hit_limit=len(tokens)==a.decode)
                row["arms"]=arms
                np.savez_compressed(f.with_suffix(".npz"),**st)
            dump(f,row)
        lengths.add(row["length"]); spans.update(row["sizes"])
        if len(block)==8:
            validate(block)
            if len(lengths)!=1 or len(spans)!=1: raise ValueError("token mismatch in block")
            block=[]; lengths.clear(); spans.clear()
        if i%64==0: print(i,manifest["count"],flush=True)
    if block or count!=manifest["count"]: raise ValueError("incomplete input")
    print("complete",count)

if __name__=="__main__": main()
