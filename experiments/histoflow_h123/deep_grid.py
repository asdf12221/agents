"""Full layer-token conditional flow grid, residual direction and wrong-normal switching."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from design import dump,file_hash
from datasets_h123 import load
from binding_screen import spans,model_for,freeze,prefix
from cf_trace import inputs,prefill
from cf_flow import condition,train,probe
from cf_report import classify,cosine,avg,auc
from measure import contribution


@torch.inference_mode()
def feature(m,tok,r,project,chunk):
    ids,events=spans(tok,r)
    p=prefix(tok,"code",False)
    cache=prefill(m,ids,chunk)
    x=torch.tensor([[ids[-1]]+p],device=m.device)
    need=r["condition"]=="conflict"
    o=m(x,past_key_values=cache,use_cache=True,output_hidden_states=True,
        output_attentions=need,logits_to_keep=1)
    hidden=[];writes=[]
    for l,h in enumerate(o.hidden_states[1:-1]):
        hidden.append(h[0].float()@project)
        if need:
            w=[contribution(m.model.layers[l].self_attn,o.attentions[l],cache,l,ix)[0][0].float()@project
               for ix in events[:3]]
            writes.append(torch.stack(w))
    data={"x":torch.stack(hidden).cpu().numpy()}
    if need:data["w"]=torch.stack(writes).cpu().numpy()
    return data


def extract(flow,out,device,d):
    config=load(flow/"config.json");rows=load(flow/"rows.json")
    meta=config["manifest"];screen=Path(meta["screen"]);args=load(screen/"manifest.json")["args"]
    if file_hash(screen/"manifest.json")!=meta["screen_hash"]:raise ValueError("wrong screen")
    tok=AutoTokenizer.from_pretrained(meta["model"],local_files_only=True)
    m=model_for(meta["model"],device)
    proj=torch.randn(m.config.hidden_size,d,generator=torch.Generator().manual_seed(config["seed"]))/d**.5
    proj=proj.to(m.device)
    p=prefix(tok,"code",False)
    freeze(out,dict(flow=str(flow),hash=file_hash(flow/"flow.npz"),seed=config["seed"],dim=d,
        tokens=["prompt_end"]+tok.convert_ids_to_tokens(p),code=file_hash(__file__)))
    for b,block,_ in inputs(screen):
        for j,r in enumerate(block):
            i=b*10+j
            if r["condition"]!="agree" and not (r["condition"]=="conflict" and rows[i]["split"]=="test"):continue
            if r["group"]!=rows[i]["group"]:raise ValueError("bad alignment")
            path=out/f"{i}.npz"
            if not path.exists():
                data=feature(m,tok,r,proj,args["chunk"])
                tmp=out/f"{i}.tmp.npz"
                np.savez_compressed(tmp,**data);tmp.replace(path)
        if b%8==0:print("grid",b,flush=True)


def categories(s,b,q):
    # 0 requested only typical, 1 alternative only, 2 both, 3 neither
    return np.where(s<=q,np.where(b<=q,2,0),np.where(b<=q,1,3))


def compute(flow,out,steps):
    meta=load(out/"manifest.json")
    if meta["hash"]!=file_hash(flow/"flow.npz"):raise ValueError("wrong flow directory")
    rows=load(flow/"rows.json")
    at,keep,strict=classify(rows)
    seed=meta["seed"]
    def read(i,k="x"):
        with np.load(out/f"{i}.npz") as f:return f[k]
    def clean(split):return [i for i,r in enumerate(rows) if r["split"]==split and r["condition"]=="agree"]
    ix=clean("fit");ref=np.stack([read(i) for i in ix])
    n,l,t,d=ref.shape
    mu=ref.mean(0);sd=ref.std(0).clip(1e-5)
    def flat(x):return x.reshape(-1,d)
    c,_=condition([rows[i] for i in ix],l,t)
    net=train(flat((ref-mu)/sd),c,steps,seed)
    del c,ref
    def score(i):
        c,b=condition([rows[i]],l,t)
        h=flat((read(i)-mu)/sd)
        s,u=probe(net,h,c,seed+5)
        v,w=probe(net,h,b,seed+5)
        return s.reshape(l,t),v.reshape(l,t),u.reshape(l,t,d)*sd,(u-w).reshape(l,t,d)*sd
    cal=np.stack([score(i)[0] for i in clean("cal")])
    q=np.quantile(cal,.95,axis=0,method="higher")
    mean=cal.mean(0);scale=cal.std(0).clip(1e-6)
    result={};profiles={};ids=[];pred=[];labels=[];family=[]
    for i in keep:
        s,b,u,direction=score(i)
        w=read(i,"w");truth,rival,matched=w[:,0],w[:,1],w[:,2]
        gap=s-b;status=categories(s,b,q)
        x=(s-mean)/scale
        vals=dict(score=x,gap=gap,requested=status==0,alternative=status==1,both=status==2,neither=status==3,
                  to_trusted=cosine(u,truth),to_rival=cosine(u,rival),to_contrast=cosine(u,truth-rival),
                  to_control=cosine(u,truth-matched),cf_to_contrast=cosine(direction,truth-rival),
                  cf_to_swap=cosine(direction,read(i)-read(at(i,"conflict",1))))
        first=np.argmax(status==1,axis=1)
        first[~np.any(status==1,axis=1)]=-1
        np.savez_compressed(out/f"{i}_maps.npz",**vals,status=status,first_alternative=first,
                            sign_flips=np.count_nonzero(np.diff(gap>0,axis=1),axis=1))
        r=rows[i]
        cohorts=["all"]+([r["choice"]] if i in strict else [])
        for name in cohorts:
            profiles.setdefault(name,[]).append((r["family"],vals))
        if i in strict:
            ids.append(i);family.append(r["family"]);labels.append(int(r["choice"]=="foil"))
            pred.append([x[-1,-1],gap[-1,-1],-vals["to_contrast"][-1,-1],
                         x[:,-1].max()-x[-1,-1],(status==1).mean()])
    for name,items in profiles.items():
        result[name]=dict(rows=len(items),families=len(set(g for g,v in items)),
            grids={k:avg([(g,v[k]) for g,v in items])["mean"] for k in items[0][1]})
    summary=dict(n_fit=n,n_cal=len(cal),steps=steps,tokens=meta["tokens"],layers=l,
                 order=["requested_only","alternative_only","both","neither"])
    levels=["terminal","gap","negative_alignment","peak_drop","alternative_fraction"]
    summary["failure_auc"]={k:auc(np.array(labels),np.array(pred).reshape(-1,5)[:,j],np.array(family))
                            for j,k in enumerate(levels)}
    summary["effective_rows"]=ids
    dump(out/"E15_E16_summary.json",summary)
    dump(out/"E15_E16_grids.json",result)
    torch.save(dict(weights=net.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd),q=torch.tensor(q)),out/"grid.pt")
    print("families",result["all"]["families"],"strict",len(ids))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("flow",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda");p.add_argument("--dim",type=int,default=32)
    p.add_argument("--steps",type=int,default=2000);p.add_argument("--cached",action="store_true")
    a=p.parse_args()
    if min(a.steps,a.dim)<1:p.error("positive settings required")
    if not a.cached: extract(a.flow,a.out,a.device,a.dim)
    compute(a.flow,a.out,a.steps)
