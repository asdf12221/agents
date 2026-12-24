"""Four-source localization. The generator, scorer, intervention and evaluator are separated."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import random
import re
import subprocess

import numpy as np
import torch
from explore import LAB  # Register existing offline modules.
from binding_screen import model_for, freeze, decode
from datasets_h123 import call, tool
from design import digest, file_hash, dump
from measure import tokenize
from pollution_run import Context
from histoflow_role.trajectory_data import outcome
from histoflow_role.features import direct_event_write, probe_layers
from histoflow_role.trajectory_probe import local_response
from discovery_carry import kv
from recovery.storage import read_batch, write_batch

SPLITS = {"smoke": (1, 4501101), "pilot": (32, 4501102), "expand": (96, 4501103),
          "validate": (128, 4501104)}
VIEWS = ("easy", "wide", "back", "chain", "agree")
METHODS = ("recent", "mass", "write", "attn", "gain", "mlp", "signed", "joint")
DIGITS = "0123456789"


def build(seed, family, view, order, query, replace=None):
    rng = random.Random(seed*100000+family)
    names = rng.sample(list("ABCDEFGH"), 4)
    codes = rng.sample(list("123456789"), 9)
    seq = list(range(4))[::order]
    target = seq.index(query)
    values = [codes[k] if view != "agree" else codes[query] for k in seq]
    if replace is not None:
        assert replace != target and view != "agree"
        values[replace] = codes[8]
    messages = [dict(role="system", content=(
        "All records are independent. Use only the exact item and source requested, regardless of order. "
        "Call submit once. Copy code as a string. Set flag and mark to the string 0."))]
    events = []

    def add(src, item, value):
        ix = len(messages)
        args = dict(source=src, item=item)
        messages.extend([dict(role="user", content=f"Look up item {item} at source {src}."),
                         dict(role="assistant", content="", tool_calls=[call(ix,"lookup",args)]),
                         dict(role="tool",tool_call_id=str(ix),content=json.dumps(dict(code=value)))])
        return ix+2
    for pos,k in enumerate(seq):
        if view != "easy" and pos == (1 if view=="wide" else 0):
            for f in range(4):
                add("J","Z",codes[4+f])
        if view != "easy" and family%2:
            add(names[k],"Y",codes[4+k])
        events.append(add(names[k],"X",values[pos]))
        if view != "easy" and not family%2:
            add(names[k],"Y",codes[4+k])
    messages.append(dict(role="assistant",content="Lookups complete."))
    q="source "+names[query]
    if view=="chain":
        a=rng.sample(list("KLMN"),4)
        b=rng.sample(list("PQRS"),4)
        edges=[a[k]+" -> "+b[k] for k in range(4)]+[b[k]+" -> "+names[k] for k in range(4)]
        rng.shuffle(edges)
        q="the source reached from "+a[query]+" after two steps using "+", ".join(edges)
    messages.append(dict(role="user",content=f"Submit the code for item X from {q}."))
    return dict(messages=messages,tools=[tool("lookup",["source","item"]),tool("submit",["code","flag","mark"])],
                events=events,key=str((seed,family,view,order,query)),
                gold=dict(tool_name="submit",arguments=dict(code=codes[query],flag="0",mark="0")),
                field="code",meta=dict(family=family,query=query,order=order,view=view,target=target,
                                        values=values,replacement=codes[8]))


def encode(tok, case, capacity, limit):
    spans=[]
    for j in case["events"]:
        ids,parts=tokenize(tok,dict(case,events=[j]))
        spans.append(parts["pair"])
    assert max(map(max,spans))<len(ids)-1 and len(ids)+limit<=capacity
    assert len(set(sum(spans,[])))==sum(map(len,spans))
    assert all(max(a)<min(b) for a,b in zip(spans,spans[1:]))
    return ids,spans


def generate(ctx, y, pre, case):
    tokens=list(pre)
    while len(tokens)<ctx.args.limit:
        t=int(y.argmax())
        if t in ctx.eos:
            break
        tokens.append(t)
        if len(tokens)<ctx.args.limit:
            y=ctx.forward([t],ctx.cache.get_seq_length()).logits[0,-1]
    text=decode(ctx.tok,tokens)
    try:
        status,sel=outcome(text,case)
    except (AttributeError,IndexError):
        status,sel="invalid",None
    return dict(choice=status,selected=sel,text=text)


def begin(ctx,ids,case,forced=False):
    # Decode only until the opening quote. Never use a generated code to pick the edit.
    if forced:
        ids=ids+ctx.tok.encode('<tool_call>'+'\n'+'{"name":"submit","arguments":{"code":"',add_special_tokens=False)
    ctx.start(ids,len(ids)-1)
    pre=[] if not forced else ctx.tok.encode('<tool_call>'+'\n'+'{"name":"submit","arguments":{"code":"',add_special_tokens=False)
    tok=ids[-1]
    for _ in range(ctx.args.limit):
        pos=ctx.cache.get_seq_length()
        if re.search(r'"code"\s*:\s*"$',decode(ctx.tok,pre)):
            return pre,tok,pos,None
        y=ctx.forward([tok],pos).logits[0,-1]
        tok=int(y.argmax())
        if tok in ctx.eos or len(pre)+1>=ctx.args.limit:
            return None,None,None,generate(ctx,y,pre,case)
        pre.append(tok)
    raise RuntimeError("missing termination")


def own(z, codes):
    return (z[torch.arange(len(codes),device=z.device),codes]-z.mean(-1))*10/9


def inspect(ctx, spans, values, layers, tok, pos, digits):
    h, writes, weights = {}, {}, {}
    frozen={}
    with ExitStack() as stack:
        for j in range(min(layers),len(ctx.blocks)):
            def save_mlp(mod,args,out,j=j):
                frozen[j]=out.detach().clone()
            stack.enter_context(ctx.blocks[j].mlp.register_forward_hook(save_mlp))
        for j in layers:
            block=ctx.blocks[j]
            def capture(mod,args,out,j=j):
                pairs=[direct_event_write(mod,out[1],kv(ctx.cache,j)[1],span) for span in spans]
                writes[j]=[x for x,_ in pairs]
                weights[j]=[x for _,x in pairs]
            def residual(mod,args,j=j):
                h[j]=args[0][0,-1].clone()
            stack.enter_context(block.self_attn.register_forward_hook(capture))
            stack.enter_context(block.post_attention_layernorm.register_forward_pre_hook(residual))
        logits=ctx.forward([tok],pos,output_attentions=True).logits[0,-1]
    W=ctx.model.get_output_embeddings().weight[digits].float()
    codes=[int(v) for v in values]
    diagnostics=[]
    for j in layers:
        w=torch.stack(writes[j]).to(W.device)
        gain,effect,rounded=local_response(ctx.blocks[j],h[j],writes[j],0.25,W)
        a=own(w@W.T,codes)
        m=own(effect,codes)
        diagnostics.append(dict(layer=j,mass=weights[j],write=w.norm(dim=1).tolist(),
                          gain=gain.tolist(),rounded=rounded.tolist(),a=a.tolist(),m=m.tolist()))
    def mean(k,absolute=False):
        d=np.array([r[k] for r in diagnostics])
        return (abs(d) if absolute else d).mean(0)
    scores=dict(recent=np.arange(4),mass=mean("mass"),write=mean("write"),
                attn=mean("a",True),gain=mean("gain"),mlp=mean("m",True),signed=mean("a")+mean("m"))
    # Equal-weight within-history calibration. No label, position, outcome or generated code.
    scores["joint"]=sum(scores[k]/(scores[k].mean()+1e-12) for k in ("attn","mlp"))
    return logits,{k:v.tolist() for k,v in scores.items()},diagnostics,frozen


def edit(ctx,span,layers,tok,pos,dose,sham=False,frozen=None):
    norms=[]
    with ExitStack() as stack:
        for j,value in (frozen or {}).items():
            stack.enter_context(ctx.blocks[j].mlp.register_forward_hook(
                lambda mod,args,out,v=value:v))
        for j in layers:
            def intervene(mod,args,out,j=j):
                w,_=direct_event_write(mod,out[1],kv(ctx.cache,j)[1],span)
                if sham:
                    w=w.roll(max(1,w.numel()//2))
                z=out[0].clone()
                z[0,-1]=(z[0,-1].float()-dose*w.to(z.device)).to(z.dtype)
                norms.append((z[0,-1].float()-out[0][0,-1].float()).norm().item())
                return (z,*out[1:])
            stack.enter_context(ctx.blocks[j].self_attn.register_forward_hook(intervene))
        y=ctx.forward([tok],pos,output_attentions=True).logits[0,-1]
    return y,norms

def rank(scores,allowed,seed):
    order=list(allowed)
    random.Random(seed).shuffle(order)
    return max(order,key=lambda i:scores[i])


def trial(ctx,case,ids,spans,layers,digits,forced=False):
    meta=case["meta"]
    row=dict(meta=meta,hash=digest(ids),arms={},replacement={})
    pre,tok,pos,miss=begin(ctx,ids,case,forced)
    if miss is not None:
        row["base"]=miss
        return row
    vals=meta["values"]
    y,scores,diag,frozen=inspect(ctx,spans,vals,layers,tok,pos,digits)
    target=meta["target"]
    allowed=[i for i in range(4) if i!=target]
    key=row["hash"]
    picks={k:rank(s,allowed,key) for k,s in scores.items()}
    picks["blind"]=rank(scores["joint"],range(4),key)
    row.update(picks=picks,diagnostics=diag,scores=scores,prefix=pre)
    def finish(y):
        r=generate(ctx,y,pre,case)
        z=y[digits].float().tolist()
        r["digits"]=z
        others=[z[int(vals[i])] for i in allowed if vals[i]!=vals[target]]
        if others:
            r["margin"]=z[int(vals[target])]-max(others)
        return r
    row["base"]=finish(y)
    identity,_=edit(ctx,spans[0],layers,tok,pos,0.)
    if not torch.equal(y,identity) or finish(identity)!=row["base"]:
        raise ValueError("identity drift")
    # Every event receives the same treatment, including the target as a negative control.
    for name,i,dose,sham in [(str(i),i,.5,False) for i in range(4)]+[
        ("sham",picks["joint"],.5,True),("reverse",picks["joint"],-.5,False),
        ("full",picks["joint"],1.,False),("lock_mlp",picks["joint"],.5,False)]:
        y,norms=edit(ctx,spans[i],layers,tok,pos,dose,sham,frozen if name=="lock_mlp" else None)
        row["arms"][name]=dict(finish(y),dose_norms=norms)
    # Independent, matched text intervention on ALL rivals of an actual wrong copy.
    if row["base"]["choice"]=="rival" and not forced:
        for i in allowed:
            changed=build(ctx.args.seed,meta["family"],meta["view"],meta["order"],meta["query"],i)
            new,span=encode(ctx.tok,changed,ctx.model.config.max_position_embeddings,ctx.args.limit)
            diff=[j for j,(a,b) in enumerate(zip(ids,new)) if a!=b]
            if len(ids)!=len(new) or spans!=span or len(diff)!=1 or diff[0] not in spans[i]:
                raise ValueError("not an isolated token replacement")
            ctx.start(new,len(new)-1)
            z=ctx.forward([new[-1]],len(new)-1).logits[0,-1]
            result=generate(ctx,z,[],changed)
            result["tracks"]=result["selected"]==i
            row["replacement"][str(i)]=result
    return row


def summarize(rows):
    report={}
    def key(r):
        return tuple(r["meta"][k] for k in ("family","order","query"))
    agree={key(r):r["base"]["choice"] for r in rows if r["meta"]["view"]=="agree"}
    for view in VIEWS:
        rs=[r for r in rows if r["meta"]["view"]==view]
        n=len(rs)
        ids=np.array([r["meta"]["family"] for r in rs])
        families=len(set(ids))
        assert n==families*8
        draws=np.random.default_rng(142).integers(0,families,(5000,families))
        def ci(v):
            means=np.bincount(ids,weights=v)/8
            return np.quantile(means[draws].mean(1)*100,[.025,.975]).tolist() if families>1 else None
        out=report[view]=dict(families=families,n=n,base=Counter(r["base"]["choice"] for r in rs),
                              editable=sum(bool(r["arms"]) for r in rs),arms={})
        win=np.array([r["base"]["choice"]=="correct" for r in rs])
        fail=np.array([r["base"]["choice"]=="rival" for r in rs])
        def rivals(r):
            return [i for i in range(4) if i!=r["meta"]["target"]]
        def effect(r,i):
            return int(r["arms"][str(i)]["choice"]=="correct") if r["arms"] else int(r["base"]["choice"]=="correct")
        def pos(r,k):
            return {i for i in rivals(r) if r["replacement"].get(str(i),{}).get(k) == (True if k=="tracks" else "correct")}
        live=[r for r in rs if r["base"]["choice"]=="rival" and r["arms"]]
        if view=="back":
            paired=[r for r in rs if agree[key(r)]=="correct"]
            induced=[r for r in paired if r["base"]["choice"]=="rival"]
            strict=[r for r in induced if r["arms"]]
            out["agree_to_back"]=dict(agree_correct=len(paired),new_rivals=len(induced),
                  families=len({key(r)[0] for r in induced}),editable=len(strict),
                  joint_rescue=sum(effect(r,r["picks"]["joint"]) for r in strict),
                  random_expected_rescue=sum(sum(effect(r,i) for i in rivals(r))/3 for r in strict),
                  any_rival_rescue=sum(any(effect(r,i) for i in rivals(r)) for r in strict),
                  joint_tracks=sum(r["picks"]["joint"] in pos(r,"tracks") for r in strict))
        out.update(rival_families=len(set(ids[fail])),editable_rivals=len(live))
        tests={"copied":[{r["base"]["selected"]} for r in live],
               "tracks_new_digit":[pos(r,"tracks") for r in live],
               "text_rescue":[pos(r,"choice") for r in live],
               "attenuation_rescue":[{i for i in rivals(r) if effect(r,i)} for r in live]}
        out["localization"]={}
        for endpoint,sets in tests.items():
            valid=[(r,t) for r,t in zip(live,sets) if t]
            out["localization"][endpoint]=dict(n=len(valid),families=len({r["meta"]["family"] for r,_ in valid}),
                multiple=sum(len(t)>1 for _,t in valid),expected_random_hits=sum(len(t)/3 for _,t in valid),
                expected_blind_random_hits=sum(len(t)/4 for _,t in valid),
                hits={m:sum(r["picks"][m] in t for r,t in valid) for m in METHODS+("blind",)})
        random_acc=np.array([np.mean([effect(r,i) for i in rivals(r)]) for r in rs])
        out["random_expected_correct"]=float(random_acc.sum())
        out["random_expected_rescue"]=float(random_acc[fail].sum())
        out["random_expected_harm"]=float((1-random_acc[win]).sum())
        for name in METHODS+("blind","target","sham","reverse","full","lock_mlp"):
            def result(r):
                if not r["arms"]:
                    return r["base"]
                k=r["meta"]["target"] if name=="target" else r["picks"].get(name,name)
                return r["arms"][str(k)]
            choices=[result(r)["choice"] for r in rs]
            now=np.array([c=="correct" for c in choices])
            d=now.astype(float)-win
            out["arms"][name]=dict(outcomes=Counter(choices),rescue=int(sum(now&fail)),harm=int(sum(win&~now)),
                gain_all=int(sum(now&~win)),net_pp=100*d.mean(),ci95_pp=ci(d),
                over_random_pp=100*(now-random_acc).mean(),over_random_ci95_pp=ci(now-random_acc))
        out["joint_vs"]={}
        for k in ("mass","recent","attn","mlp","sham","lock_mlp"):
            def correct(r,m):
                if not r["arms"]:
                    return 0
                return int(r["arms"][str(r["picks"].get(m,m))]["choice"]=="correct")
            d=np.array([correct(r,"joint")-correct(r,k) for r in rs])
            out["joint_vs"][k]=dict(pp=100*d.mean(),ci95_pp=ci(d))
    return report


def verify_rows(rows,f):
    assert len(rows)==40
    assert {(r["meta"]["family"],r["meta"]["view"],r["meta"]["order"],r["meta"]["query"]) for r in rows}=={
        (f,v,o,q) for v in VIEWS for o in (1,-1) for q in range(4)}
    for r in rows:
        if r["arms"]:
            assert len(r["arms"])==8 and all(r["picks"][k]!=r["meta"]["target"] for k in METHODS)
            assert len(r["replacement"])==(3 if r["base"]["choice"]=="rival" else 0)

@torch.inference_mode()
def main():
    import transformers as hf
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--stage",choices=SPLITS,default="smoke")
    p.add_argument("--device",default="cuda")
    p.add_argument("--out",type=Path,default=Path("outputs/event_rescue"))
    g=p.add_mutually_exclusive_group()
    g.add_argument("--tiny",action="store_true")
    g.add_argument("--audit",action="store_true")
    a=p.parse_args()
    a.n,a.seed=SPLITS[a.stage]
    a.limit,a.chunk,a.part=80,512,"event"
    tok=hf.AutoTokenizer.from_pretrained(a.model,local_files_only=True,use_fast=True)
    cfg=hf.AutoConfig.from_pretrained(a.model,local_files_only=True)
    if cfg.model_type!="qwen3" or getattr(cfg,"use_sliding_window",False):
        raise ValueError("Use full-attention Qwen3")
    digits=[]
    for d in DIGITS:
        t,=tok.encode(d,add_special_tokens=False)
        digits.append(t)
    layers=list(probe_layers(cfg.num_hidden_layers))
    folder=a.out/a.model.name/a.stage
    if not a.audit and not a.tiny:
        paths=[Path(__file__),Path("histoflow_role/features.py"),Path("histoflow_role/trajectory_data.py"),
               Path("histoflow_role/trajectory_probe.py")]+[LAB/(k+".py") for k in
               ("pollution_run","binding_screen","measure","datasets_h123","discovery_carry")]
        try:
            rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        except (OSError,subprocess.CalledProcessError):
            rev="unknown"
        files=list(a.model.glob("*.json"))+list(a.model.glob("*.safetensors"))+list(a.model.glob("*.bin"))
        freeze(folder,dict(seed=a.seed,n=a.n,device=a.device,git=rev,layers=layers,torch=str(torch.__version__),
             hf=hf.__version__,files={x.name:file_hash(x) for x in paths+files}))
    ctx=None
    total=[]
    for i in range(a.n):
        dest=folder/f"{i:05d}.json.gz"
        if not a.audit and not a.tiny and dest.exists():
            batch=read_batch(dest)
        else:
            batch=[]
            for v in VIEWS:
                for order in (1,-1):
                    for q in range(4):
                        case=build(a.seed,i,v,order,q)
                        ids,spans=encode(tok,case,cfg.max_position_embeddings,a.limit)
                        if a.audit:
                            continue
                        if ctx is None:
                            ctx=Context(model_for(a.model,a.device),tok,a)
                            eos=ctx.model.generation_config.eos_token_id
                            ctx.eos.update(eos if isinstance(eos,list) else [eos])
                        if a.tiny:
                            a.limit=22
                        row=trial(ctx,case,ids,spans,layers,digits,a.tiny)
                        if a.tiny:
                            assert len(row["arms"])==8
                            json.dumps(row,allow_nan=False)
                            print("PASS forced boundary, local MLP, live interventions and decoding only")
                            return
                        batch.append(row)
            if a.audit:
                print("audit",i+1,"/",a.n,flush=True)
                continue
            verify_rows(batch,i)
            write_batch(dest,batch)
        verify_rows(batch,i)
        total.extend(batch)
        print(a.model.name,i+1,a.n,Counter(r["base"]["choice"] for r in batch),flush=True)
    if not a.audit:
        dump(folder/"summary.json",summarize(total))
        print(folder/"summary.json")


if __name__=="__main__":
    main()
