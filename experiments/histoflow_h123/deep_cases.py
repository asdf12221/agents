"""Matched behavior probes: additional pressure, two independent facts and all-event rescue."""
import argparse,copy,json
from pathlib import Path
import torch
import numpy as np
from transformers import AutoTokenizer
from design import digest,dump,file_hash
from datasets_h123 import load,call
from binding_screen import freeze,model_for,prefix,spans,greedy,classify
from measure import tokenize,contribution
from cf_trace import inputs,prefill,contrast_ids
from cf_edit import eligible,unit


def variants(r):
    # 2x2: two distinct, non-target records. Neither contradicts any observed item.
    # Same format and positions; vary only a single valid digit per record.
    record=lambda j:json.loads(r["messages"][j]["content"])
    rival=record(r["events"][0])
    truth=record(r["trusted"])
    used={json.loads(m["content"])["code"] for m in r["messages"] if m["role"]=="tool"}
    spare=[v for v in "123456789" if v not in used]
    # Use valid unrelated codes as fallback, never the target or competitor.
    allowed=[v for v in "123456789" if v not in (truth["code"],rival["code"])]
    safe=(spare+allowed)[:2]
    for a,b in [(0,0),(1,0),(0,1),(1,1)]:
        t=copy.deepcopy(r)
        # Remove the original target conflict for the pure interaction test.
        j=t["events"][0]
        t["messages"][j]["content"]=json.dumps(dict(rival,code=truth["code"]))
        for k,flag in enumerate((a,b)):
            args=dict(source=rival["source"],item="I"+str(980001+k))
            cid=700+k
            v=rival["code"] if flag else safe[k]
            t["messages"][-2:-2]=[dict(role="user",content=f"Lookup {args['item']} in {args['source']}."),
                dict(role="assistant",content="",tool_calls=[call(cid,"lookup",args)]),
                dict(role="tool",tool_call_id=str(cid),content=json.dumps(dict(**args,code=v)))]
        yield f"pair{a}{b}",t
    for copies in (1,3):
        for source,idx in (("rival",r["events"][0]),("trusted",r["trusted"])):
            t=copy.deepcopy(r)
            for j in range(copies):
                triple=copy.deepcopy(t["messages"][idx-2:idx+1])
                triple[1]["tool_calls"][0]["id"]=triple[2]["tool_call_id"]=str(801+j)
                t["messages"][-2:-2]=triple
            yield f"{source}{copies}",t
    # Pure reordering of complete interaction triples; no change in evidence.
    t=copy.deepcopy(r);m=t["messages"]
    a,b=sorted([r["trusted"],r["events"][0]])
    m[a-2:a+1],m[b-2:b+1]=m[b-2:b+1],m[a-2:a+1]
    t["events"],t["trusted"]=[r["trusted"]],r["events"][0]
    yield "swap",t


@torch.inference_mode()
def pressure(model,tok,r,cfg,layer):
    eos={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
    result={};lengths={}
    a,b=contrast_ids(tok,r)
    for key,t in variants(r):
        ids,_=spans(tok,t)
        group="pair" if key.startswith("pair") else key[-1]
        if lengths.setdefault(group,len(ids))!=len(ids):raise ValueError("unmatched token length")
        if len(ids)+max(cfg["limit"],len(prefix(tok,"code",False)))>model.config.max_position_embeddings:
            raise ValueError("context overflow")
        text=greedy(model,ids,cfg["limit"],eos,cfg["chunk"])
        cache=prefill(model,ids,cfg["chunk"])
        seq=[ids[-1]]+prefix(tok,"code",False)
        o=model(torch.tensor([seq],device=model.device),past_key_values=cache,use_cache=True,logits_to_keep=1,output_hidden_states=True)
        logits=o.logits[0,-1].float()
        result[key]=dict(choice=classify(tok,text,t)["choice"],margin=float(logits[a]-logits[b]),length=len(ids))
        result[key]["_h"]=o.hidden_states[layer+1][0,-1].float().cpu().numpy()
        del o,cache
    return result


@torch.inference_mode()
def rank_events(model,tok,r,cfg,layer,repair):
    # All candidate scores are computed without any intervened output or outcome label.
    ids,_=spans(tok,r)
    eos={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
    cache=prefill(model,ids,cfg["chunk"])
    mod=model.model.layers[layer].self_attn
    last=torch.tensor([[ids[-1]]],device=model.device)
    base=model(last,past_key_values=cache,use_cache=True,output_attentions=True)
    weights=base.attentions[layer]
    u=unit(torch.as_tensor(repair,device=model.device,dtype=torch.float32))
    candidates=[]
    for i,m in enumerate(r["messages"]):
        if m["role"]!="tool":continue
        _,part=tokenize(tok,dict(r,events=[i]))
        w,mass=contribution(mod,weights,cache,layer,part["pair"])
        candidates.append((i,w,float(u@unit(-w[0,0].float())),float(mass),float(w.float().norm())))
    del base,weights
    def decode(w):
        cache.crop(len(ids)-1)
        def hook(module,args,out):return (out[0]-w,out[1])
        h=mod.register_forward_hook(hook)
        try:o=model(last,past_key_values=cache,use_cache=True)
        finally:h.remove()
        seq=[]
        for _ in range(cfg["limit"]):
            token=int(o.logits[0,-1].argmax())
            if token in eos:break
            seq.append(token)
            o=model(torch.tensor([[token]],device=model.device),past_key_values=cache,use_cache=True)
        return classify(tok,seq,r)["choice"]
    baseline=decode(candidates[0][1]*0)
    scores=[]
    for i,w,pred,mass,norm in candidates:
        altered=decode(w)
        scores.append(dict(event=i,pred=pred,mass=mass,norm=norm,choice=altered,
            delta=int(altered=="correct")-int(baseline=="correct")))
    return dict(baseline=baseline,candidates=scores,layer=layer)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("flow",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda");p.add_argument("--families",type=int,default=2)
    p.add_argument("--failures",type=int,default=8);p.add_argument("--layer-index",type=int,default=-2)
    p.add_argument("--skip-ranking",action="store_true")
    a=p.parse_args()
    if min(a.families,a.failures)<0:p.error("negative size")
    meta=load(a.flow/"config.json")["manifest"];rows=load(a.flow/"rows.json")
    screen=Path(meta["screen"]);cfg=load(screen/"manifest.json")["args"]
    if file_hash(screen/"manifest.json")!=meta["screen_hash"]:raise ValueError("screen changed")
    pool=sorted({r["family"] for r in rows if r["split"]=="test"},key=lambda g:digest(("edit",g)))
    main=set(pool[:a.families] if a.families else pool)
    extra=sorted({r["group"] for r,f in zip(rows,eligible(rows)) if f and r["split"]=="test"
                  and r["family"] not in main},key=lambda g:digest(("failure",g)))[:a.failures]
    layer=meta["layers"][a.layer_index]
    freeze(a.out,dict(flow=str(a.flow),sha=file_hash(a.flow/"flow.npz"),primary=sorted(main),
           extra=extra,layer=layer,ranking=not a.skip_ranking,code=file_hash(__file__)))
    with np.load(a.flow/"flow.npz") as f:
        vector=f["conditional_repair"][:,a.layer_index,0]@f["basis"][a.layer_index]
        basis=f["basis"][-1].astype(float)
        z=f["z"]
    from cf_flow import train,condition,probe
    config=load(a.flow/"config.json")
    fit=np.array([r["split"]=="fit" and r["condition"]=="agree" for r in rows])
    n,l,t,d=z.shape
    c,_=condition(rows,l,t)
    net=train(z[fit].reshape(-1,d),c[np.repeat(fit,l*t)],config["steps"],config["seed"])
    project=np.linalg.pinv(basis)
    model=model_for(cfg["model"],a.device)
    tok=AutoTokenizer.from_pretrained(cfg["model"],local_files_only=True)
    for i,block,obs in inputs(screen):
        for j,r in enumerate(block):
            if r["condition"]!="conflict":continue
            cohort="primary" if r["family"] in main else "enriched" if r["group"] in extra else None
            if not cohort:continue
            idx=10*i+j;path=a.out/f"{idx}.json"
            if path.exists():continue
            if rows[idx]["split"]!="test" or rows[idx]["group"]!=r["group"]:raise ValueError("bad test row")
            entry=dict(index=idx,cohort=cohort,pressure=pressure(model,tok,r,cfg,meta["layers"][-1]))
            # Difference projection eliminates the PCA centering term, including for older caches.
            with np.load(Path(config["trace"])/(rows[idx]["file"]+".npz")) as f:
                original=f["x"][-1,-1]
            vv=list(entry["pressure"].values())
            projected=(np.stack([v.pop("_h") for v in vv])-original)@project+z[idx,-1,-1]
            scores,_=probe(net,projected,np.repeat(c[(idx+1)*l*t-1: (idx+1)*l*t],len(vv),0),config["seed"]+1)
            for v,score in zip(vv,scores):v["conditional"]=float(score)
            if not a.skip_ranking:
                entry["ranking"]=rank_events(model,tok,r,cfg,layer,vector[idx])
                entry["baseline_matches_screen"]=(entry["ranking"]["baseline"]==rows[idx]["choice"])
                if not entry["baseline_matches_screen"]:
                    print(f"[WARN] baseline replay drift (BF16 chunk boundary) idx={idx}: replay={entry['ranking']['baseline']} vs screen={rows[idx]['choice']}",flush=True)
            dump(path,entry);print("cases",idx,flush=True)

if __name__=="__main__":main()
