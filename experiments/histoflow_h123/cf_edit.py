"""Held-out residual-stream interventions. Score all signs at identical relative L2 doses."""
from pathlib import Path
import argparse
import numpy as np
import torch
from transformers import AutoTokenizer
from binding_screen import prefix,model_for,spans,freeze,classify
from cf_trace import inputs,contrast_ids,prefill
from design import digest,dump,file_hash
from datasets_h123 import load
from measure import contribution


def eligible(rows):
    cells={(r["group"],r["side"],r["condition"]):r["choice"] for r in rows}
    return [all(cells[r["group"],r["side"],tag]=="correct" for tag in ("agree","missing","other")) and
            r["choice"]=="foil" and r["condition"]=="conflict" for r in rows]


def unit(v): return v/v.norm().clamp_min(1e-12)


@torch.inference_mode()
def edit(model,tok,r,layers,z,index,doses,chunk,free,limit,seed):
    ids,events=spans(tok,r)
    p=prefix(tok,"code",False)
    cache=prefill(model,ids,chunk)
    a,b=contrast_ids(tok,r)
    x=torch.tensor([[ids[-1]]+p],device=model.device)
    eos={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
    def trial(layer=None,pos=0,direction=None,scale=0.,generate=False):
        cache.crop(len(ids)-1)
        def hook(mod,ins,out):
            raw=out[0] if isinstance(out,tuple) else out
            h=raw.clone()
            h[0,pos]=(h[0,pos].float()+scale*direction).to(raw.dtype)
            return (h,*out[1:]) if isinstance(out,tuple) else h
        handle=None if layer is None else model.model.layers[layer].register_forward_hook(hook)
        try:
            output=model(x[:,:1] if generate else x,past_key_values=cache,use_cache=True,logits_to_keep=1)
        finally:
            if handle: handle.remove()
        if not generate:
            v=output.logits[0,-1].float()
            return dict(margin=float(v[a]-v[b]),next=int(v.argmax()))
        tokens=[]
        for _ in range(limit):
            token=int(output.logits[0,-1].argmax())
            if token in eos: break
            tokens.append(token)
            output=model(torch.tensor([[token]],device=model.device),past_key_values=cache,use_cache=True)
        return classify(tok,tokens,r)["choice"]
    base=trial()
    natural=trial(generate=True) if free else None
    cache.crop(len(ids)-1)
    o=model(x,past_key_values=cache,use_cache=True,output_hidden_states=True,output_attentions=True,logits_to_keep=1)
    saved=[]
    for l,layer in enumerate(layers):
        w,_=contribution(model.model.layers[layer].self_attn,o.attentions[layer],cache,layer,events[1])
        for s,pos in enumerate([0,len(p)//2,len(p)]):
            h=o.hidden_states[layer+1][0,pos].float()
            def lift(key):
                return torch.as_tensor(z[key][index,l,s]@z["basis"][l],device=model.device,dtype=torch.float32)
            fm=unit(lift("conditional_dir"))
            predicted=unit(lift("conditional_repair"))
            generator=torch.Generator().manual_seed(int(digest((seed,index,l,s))[:8],16))
            random=unit(torch.randn(h.numel(),generator=generator).to(model.device))
            suppress=unit(-w[0,pos].float())
            directions={"fm":fm,"reverse":-fm,"ridge":unit(lift("ridge_dir")),
                        "random":random,"suppress":suppress,"repair":predicted}
            saved.append((layer,s,pos,h.norm().item(),directions,float(predicted@suppress)))
    del o
    results=[]
    for layer,s,pos,norm,directions,pred in saved:
        if trial(layer,pos,directions["fm"],0)!=base: raise ValueError("sham mismatch")
        for name,direction in directions.items():
            if direction.norm()<.99: continue
            for dose in doses:
                t=trial(layer,pos,direction,dose*norm)
                record=dict(layer=layer,stage=s,arm=name,dose=dose,gain=t["margin"]-base["margin"],
                            margin=t["margin"],next_correct=t["next"]==a,next_foil=t["next"]==b,
                            predicted_alignment=pred)
                # Only the prompt stage is common to all possible free output formats.
                if free and s==0: record["free"]=trial(layer,pos,direction,dose*norm,True)
                results.append(record)
    return dict(base=base,free_base=natural,trials=results)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("flow",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--doses",type=float,nargs="+",default=[.01,.03,.08])
    p.add_argument("--families",type=int,default=2,help="unselected test families, 0 for all")
    p.add_argument("--failures",type=int,default=8,help="extra strict failures with source-swapped twins")
    p.add_argument("--free",action="store_true")
    a=p.parse_args()
    if any(not 0<x<=1 for x in a.doses) or min(a.families,a.failures)<0: p.error("bad design")
    cfg=load(a.flow/"config.json");meta=cfg["manifest"];rows=load(a.flow/"rows.json")
    with np.load(a.flow/"flow.npz") as f:z=dict(f)
    pool=sorted({r["family"] for r in rows if r["split"]=="test"},key=lambda g:digest(("edit",g)))
    primary=set(pool[:a.families] if a.families else pool)
    extra=sorted({r["group"] for r,fail in zip(rows,eligible(rows)) if fail and r["split"]=="test"
                  and r["family"] not in primary},key=lambda g:digest(("failure",g)))[:a.failures]
    root=Path(meta["screen"]);args=load(root/"manifest.json")["args"]
    if file_hash(root/"manifest.json")!=meta["screen_hash"]: raise ValueError("screen changed")
    freeze(a.out,dict(flow=str(a.flow),flow_hash=file_hash(a.flow/"flow.npz"),primary=sorted(primary),
        extra=extra,free=a.free,doses=a.doses,code=file_hash(__file__)))
    tok=AutoTokenizer.from_pretrained(meta["model"],local_files_only=True)
    m=model_for(meta["model"],a.device)
    for i,block,screen in inputs(root):
        for j,r in enumerate(block):
            if r["condition"]!="conflict": continue
            kind="primary" if r["family"] in primary else "enriched" if r["group"] in extra else None
            if not kind: continue
            idx=i*10+j
            path=a.out/f"{idx}.json"
            if path.exists(): continue
            row=rows[idx]
            if row["group"]!=r["group"] or row["split"]!="test": raise ValueError("misaligned rows")
            out=edit(m,tok,r,meta["layers"],z,idx,a.doses,args["chunk"],a.free,args["limit"],cfg["seed"])
            if abs(out["base"]["margin"]-row["margin"]["early_code"])>.01: raise ValueError("logits changed")
            out["free_base_matches_screen"]=(not a.free) or (out["free_base"]==row["choice"])
            if a.free and not out["free_base_matches_screen"]:
                print(f"[WARN] decode mismatch (BF16 chunk boundary) idx={idx}: replay={out['free_base']} vs screen={row['choice']}",flush=True)
            dump(path,dict(index=idx,cohort=kind,family=r["family"],**out))
            print("edit",idx,kind,flush=True)


if __name__=="__main__": main()
