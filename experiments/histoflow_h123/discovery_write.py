"""D1. Does moving a fixed attention budget between sources change which value wins?"""
import argparse,math
from pathlib import Path
from collections import defaultdict
import torch
import numpy as np
from binding_screen import model_for,freeze,spans,prefix,greedy,classify
from cf_trace import contrast_ids,prefill
from source_mechanism import route_family
from source_report import summary,read
from design import dump,digest,file_hash
from transformers import AutoTokenizer


def redistribute(a,b,log_odds):
    # Per head, preserve total weight of both events and token proportions within each.
    a=a.float();b=b.float()
    if log_odds==0:return a,b
    x=a.sum(-1,keepdim=True);y=b.sum(-1,keepdim=True)
    scale=math.exp(log_odds)
    w=(x+y)/(x*scale+y).clamp_min(1e-30)
    return a*(w*scale),b*w


def adjustment(attention,values,proj,pair,amount):
    ix=[torch.as_tensor(k,device=values.device) for k in pair]
    a,b=[attention[:,:,-1:,:].index_select(-1,k) for k in ix]
    u,v=redistribute(a,b,amount)
    def part(alpha,k):
        val=values.index_select(-2,k).repeat_interleave(attention.shape[1]//values.shape[1],dim=1)
        return alpha@val.float()
    delta=part(u-a.float(),ix[0])+part(v-b.float(),ix[1])
    return torch.nn.functional.linear(delta.transpose(1,2).flatten(2).to(values.dtype),proj.weight)


@torch.inference_mode()
def study(model,tok,r,args,layers):
    ids,e=spans(tok,r);a,b=contrast_ids(tok,r)
    eos={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
    if len(ids)+max(64,args.limit)>model.config.max_position_embeddings:raise ValueError("context overflow")
    history=greedy(model,ids,args.limit,eos,args.chunk)
    parsed=classify(tok,history,r)
    runs={k:prefix(tok,k,False) for k in ("code","flag")}
    runs["late"]=prefix(tok,"code",True)
    if parsed["before"] is not None:runs["natural"]=history[:parsed["before"]]
    cache=prefill(model,ids,args.chunk)
    result={"choice":parsed["choice"],"side":r["side"],"phases":{}}
    for phase,p in runs.items():
        # All interventions touch only the prediction site. Reuse earlier K/V exactly.
        cache.crop(len(ids)-1)
        seq=[ids[-1]]+p
        if len(seq)>1:
            model(torch.tensor([seq[:-1]],device=model.device),past_key_values=cache,use_cache=True,logits_to_keep=1)
        last=torch.tensor([[seq[-1]]],device=model.device)
        def forward(layer=None,delta=None,capture=False):
            cache.crop(len(ids)+len(p)-1)
            def hook(mod,inp,out):
                return (out[0]+delta,out[1])
            h=layer.register_forward_hook(hook) if layer is not None else None
            try:
                o=model(last,past_key_values=cache,use_cache=True,output_attentions=True)
                logits=o.logits[0,-1].float()
                y=logits[[a,b]].tolist()
                return (y[0]-y[1],int(logits.argmax())),o.attentions if capture else None
            finally:
                if h:h.remove()
        base,attn=forward(capture=True)
        if phase=="natural" and base[1]!=history[len(p)]:
            result["drift"]=True
            continue
        values=[]
        for j in layers:
            mod=model.model.layers[j].self_attn
            kv=cache.layers[j].values if hasattr(cache,"layers") else cache.value_cache[j]
            for tag,pair in (("target",e[:2]),("control",e[2:])):
                ds=[adjustment(attn[j],kv,mod.o_proj,pair,sign*math.log(args.factor)) for sign in (1,-1)]
                values.append((j,tag,ds))
        del attn
        trials=[]
        for j,tag,ds in values:
            mod=model.model.layers[j].self_attn
            if tag=="target" and forward(mod,ds[0]*0)[0]!=base:raise ValueError("sham failed")
            pos,neg=[forward(mod,d)[0] for d in ds]
            trials.append(dict(layer=j,event=tag,positive=pos[0]-base[0],negative=neg[0]-base[0],
                               odd=(pos[0]-neg[0])/2,even=(pos[0]+neg[0])/2-base[0],
                               norm=sum(float(d.float().norm()) for d in ds)/2,
                               token_delta=int(pos[1]==a)-int(neg[1]==a)))
        # New layer sees the modified input. Recompute its local shift from the new attention.
        joint={}
        first=args.anchor
        if first in layers and first+1 in layers:
            for tag,pair in (("target",e[:2]),("control",e[2:])):
                def double(sign1,sign2):
                    def register(j,sign):
                        def change(mod,inp,out):
                            value,att=out
                            v=cache.layers[j].values if hasattr(cache,"layers") else cache.value_cache[j]
                            return value+adjustment(att,v,mod.o_proj,pair,sign*math.log(args.factor)),att
                        return model.model.layers[j].self_attn.register_forward_hook(change)
                    handles=[]
                    try:
                        handles.append(register(first,sign1))
                        handles.append(register(first+1,sign2))
                        return forward()[0][0]-base[0]
                    finally:
                        for h in handles:h.remove()
                if abs(double(0,0))>.001:raise ValueError("paired sham mismatch")
                left,right=[next(x for x in trials if x["layer"]==j and x["event"]==tag)
                            for j in (first,first+1)]
                pp,nn,pn,npair=double(1,1),double(-1,-1),double(1,-1),double(-1,1)
                joint[tag]=dict(same=(pp-nn)/2,opposed=(pn-npair)/2,
                     nonadditive_plus=pp-left["positive"]-right["positive"],
                     nonadditive_minus=nn-left["negative"]-right["negative"],
                     interaction=(pp+nn-pn-npair)/4)
        result["phases"][phase]=dict(margin=base[0],token=base[1],trials=trials,joint=joint)
    return result


def analyze(root):
    meta=read(root/"manifest.json")
    if meta["args"]["audit"]:raise ValueError("audit only")
    totals=defaultdict(list);drift=0
    anchor=meta["anchor"]
    for i in range(meta["args"]["n"]):
        for r in read(root/f"{i:05d}.json"):
            drift+=int(r.get("drift",False))
            gaps={}
            for phase,x in r["phases"].items():
                if x["joint"]:
                    for key,val in x["joint"]["target"].items():
                        totals[f"{phase}/joint/{key}"].append((i,[val,x["joint"]["control"][key],val-x["joint"]["control"][key]]))
                pairs={(t["layer"],t["event"]):t for t in x["trials"]}
                for l in meta["layers"]:
                    target,ctrl=[pairs[l,k] for k in ("target","control")]
                    gap=target["odd"]-ctrl["odd"]
                    gaps[phase,l]=gap
                    totals[f"{phase}/L{l}"].append((i,[target["odd"],ctrl["odd"],gap,target["even"],
                          target["norm"],ctrl["norm"],target["token_delta"]]))
            for phase in ("code","late","natural"):
                if phase not in r["phases"]:continue
                for l in meta["layers"]:
                    totals[f"{phase}_minus_flag/L{l}"].append((i,gaps[phase,l]-gaps["flag",l]))
                local=[anchor-2,anchor-1,anchor,anchor+1,anchor+2]
                if all(j in meta["layers"] for j in local):
                    f=lambda j:gaps[phase,j]-gaps["flag",j]
                    totals[phase+"/anchor_minus_flanks"].append((i,f(anchor)-(f(anchor-2)+f(anchor+2))/2))
                    totals[phase+"/next_minus_anchor"].append((i,f(anchor+1)-f(anchor)))
    dump(root/"effects.json",dict(drift=drift,estimates={k:summary(v) for k,v in totals.items()}))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("--model",default="models/Qwen3-1.7B")
    p.add_argument("--device",default="cuda");p.add_argument("--seed",type=int,default=58013)
    p.add_argument("--n",type=int,default=12);p.add_argument("--gap",type=int,default=6)
    p.add_argument("--chunk",type=int,default=512);p.add_argument("--limit",type=int,default=80)
    p.add_argument("--factor",type=float,default=2.);p.add_argument("--hops",type=int,choices=range(4),default=0)
    p.add_argument("--cached",action="store_true");p.add_argument("--audit",action="store_true")
    p.add_argument("--layers",nargs="+",type=int);p.add_argument("--anchor",type=int)
    args=p.parse_args()
    if args.cached:return analyze(args.out)
    if not 1<args.factor<=10 or min(args.n,args.limit,args.chunk)<1:p.error("invalid design")
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    if not args.audit:model=model_for(args.model,args.device)
    depth=len(model.model.layers) if not args.audit else 28
    center=args.anchor if args.anchor is not None else {28:20,36:24}.get(depth,depth//2)
    layers=args.layers or sorted({2,*range(center-2,center+3)})
    if not args.audit and not (0<=min(layers)<=max(layers)<depth):p.error("invalid layer")
    args.anchor=center
    freeze(args.out,dict(layers=layers,anchor=center,code=file_hash(__file__),template=digest(tok.chat_template),
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}))
    for i in range(args.n):
        path=args.out/f"{i:05d}.json"
        if path.exists():continue
        pair=[r for (d,q,v,o),r in route_family(args.seed,i,args.gap,"copy") if d==args.hops and v==o==1]
        ia,ib=[spans(tok,r)[0] for r in pair]
        if len(ia)!=len(ib) or sum(x!=y for x,y in zip(ia,ib))!=1:raise ValueError("bad selector")
        dump(path,[] if args.audit else [study(model,tok,r,args,layers) for r in pair])
        print("write",i+1,flush=True)
    if not args.audit:analyze(args.out)

if __name__=="__main__":main()
