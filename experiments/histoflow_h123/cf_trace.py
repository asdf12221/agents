"""Frozen Qwen3. Trace two field positions, natural prefixes and a crossed event control."""
import argparse,copy
from pathlib import Path
import torch
import numpy as np
from transformers import AutoTokenizer
from binding_screen import model_for,spans,prefix,freeze,greedy,classify
from binding_data import blocks
from datasets_h123 import load
from design import digest,file_hash,dump
from measure import contribution


def cells(block):
    for side in (0,1):
        d={r["condition"]:r for r in block if r["side"]==side}
        both=copy.deepcopy(d["conflict"])
        j=both["matched"]
        both["messages"][j]=d["other"]["messages"][j]
        both["condition"]="joint"
        yield from [*d.values(),both]


def inputs(root):
    meta=load(root/"manifest.json")
    if meta["args"]["audit"]: raise ValueError("need a free generation screen")
    path=meta["args"]["input"]
    if file_hash(path)!=meta["design"]["sha256"]: raise ValueError("different dataset")
    for i,block in enumerate(blocks(path)):
        raw=load(root/f"{i:06d}.json")
        if len(raw)!=8 or any(a["group"]!=b["group"] for a,b in zip(raw,block)):
            raise ValueError("bad screen")
        yield i,list(cells(block)),{(a["side"],a["condition"]):a for a in raw}


def contrast_ids(tok,r):
    codes=[tok.encode(v,add_special_tokens=False) for v in (r["gold"]["arguments"]["code"],r["foil"])]
    if any(len(x)!=1 for x in codes) or codes[0]==codes[1]: raise ValueError("non-singleton contrast")
    return codes[0][0],codes[1][0]


def prefill(m,ids,chunk):
    cache=None
    for i in range(0,len(ids)-1,chunk):
        x=torch.tensor([ids[i:min(len(ids)-1,i+chunk)]],device=m.device)
        cache=m(x,past_key_values=cache,use_cache=True,logits_to_keep=1).past_key_values
    return cache


@torch.inference_mode()
def trace(m,tok,r,obs,layers,chunk,extra):
    ids,events=spans(tok,r)
    if obs and digest(ids)!=obs["prompt"]: raise ValueError("prompt mismatch")
    a,b=contrast_ids(tok,r)
    cache=prefill(m,ids,chunk)
    labels=["early_code","early_flag","late_code","late_flag"]
    seqs=[prefix(tok,field,late) for late in (False,True) for field in ("code","flag")]
    if extra and obs and obs["before"] is not None:
        labels.append("natural");seqs.append(obs["tokens"][:obs["before"]])
    out={};margins={}
    for k,(name,p) in enumerate(zip(labels,seqs)):
        if not extra and k>0: break
        cache.crop(len(ids)-1)
        if len(ids)+len(p)>m.config.max_position_embeddings: raise ValueError("overflow")
        x=torch.tensor([[ids[-1]]+p],device=m.device)
        o=m(x,past_key_values=cache,use_cache=True,output_hidden_states=True,
            output_attentions=extra,logits_to_keep=1)
        if k==0:
            # after each selected block, before the final RMSNorm
            out["x"]=torch.stack([o.hidden_states[l+1][0,[0,len(p)//2,-1]] for l in layers]).float().cpu().numpy()
        margins[name]=float(o.logits[0,-1,a].float()-o.logits[0,-1,b].float())
        if extra:
            curves=[]
            for j,attn in enumerate(o.attentions):
                w=[]
                for ix in events:
                    v,_=contribution(m.model.layers[j].self_attn,attn,cache,j,ix)
                    w.append(v[0].float().norm(dim=-1))
                curves.append(torch.stack(w))
            out[name]=torch.stack(curves).cpu().numpy()
            out[name+"_prefix"]=np.array(p)
        del o
    return out,margins


def main():
    p=argparse.ArgumentParser()
    p.add_argument("screen",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda")
    a=p.parse_args();meta=load(a.screen/"manifest.json")
    cfg=meta["args"]
    tok=AutoTokenizer.from_pretrained(cfg["model"],local_files_only=True)
    m=model_for(cfg["model"],a.device)
    layers=sorted(set(round((len(m.model.layers)-2)*f) for f in (.25,.5,.75,1)))
    freeze(a.out,dict(screen=str(a.screen),screen_hash=file_hash(a.screen/"manifest.json"),
        layers=layers,model=cfg["model"],code=file_hash(__file__),dim=m.config.hidden_size))
    for i,block,screen in inputs(a.screen):
        for j,r in enumerate(block):
            f=a.out/f"{i:06d}_{j}.json";z=f.with_suffix(".npz")
            if f.exists() and z.exists(): continue
            obs=screen.get((r["side"],r["condition"]))
            st,margin=trace(m,tok,r,obs,layers,cfg["chunk"],r["condition"]=="conflict")
            if not all(np.isfinite(v).all() for v in st.values()): raise ValueError("invalid feature")
            np.savez_compressed(z,**st)
            info={k:r[k] for k in ("group","family","side","level","mode","condition","schema_first","authority")}
            info.update(choice=obs["choice"] if obs else None,margin=margin,code_rank=obs.get("code_rank") if obs else None)
            dump(f,info)
        if i%5==0: print("trace",i,flush=True)

if __name__=="__main__": main()
