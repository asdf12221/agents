"""No training. Fixed-history, token-matched selector experiment with a full factorial control."""
import argparse,copy,itertools,random,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from binding_data import make_group
from binding_screen import spans,prefix,model_for,greedy,classify,freeze
from design import digest,dump,file_hash
from datasets_h123 import load
from cf_trace import prefill,contrast_ids
from measure import contribution

SIGNS=list(itertools.product([1,-1],repeat=3))
NAMES=("value_bias","query","source_preference","order","binding","query_order","recency","binding_order")


def design(q,v,o):
    return np.array([1,q,v,o,q*v,q*o,-v*o,q*v*o])


def coefficients(values):
    return np.stack([design(*k) for k in SIGNS]).T@np.array([values[k] for k in SIGNS])/8


def crossed(pair,q,v,o):
    t=copy.deepcopy(pair[int(q<0)])
    m=t["messages"]
    first,second=(p["trusted"] for p in pair)
    if v<0:
        a,b=[json.loads(m[k]["content"]) for k in (first,second)]
        a["code"],b["code"]=b["code"],a["code"]
        for k,r in zip([first,second],[a,b]):m[k]["content"]=json.dumps(r)
        t["gold"]["arguments"]["code"],t["foil"]=t["foil"],t["gold"]["arguments"]["code"]
    if o<0:
        for x,y in ((first,second),(pair[0]["trusted_other"],pair[1]["trusted_other"])):
            m[x-2:x+1],m[y-2:y+1]=m[y-2:y+1],m[x-2:x+1]
        t["side"]=1-t["side"]
        t["trusted"],t["events"]=t["events"][0],[t["trusted"]]
        t["trusted_other"],t["matched"]=t["matched"],t["trusted_other"]
    r=json.loads(m[t["trusted"]]["content"])
    if r["source"]!=t["authority"] or t["mapping"].get(r["code"],r["code"])!=t["gold"]["arguments"]["code"]:
        raise ValueError("invalid source/value permutation")
    return t


def route_family(seed,i,gap,mode):
    b=list(make_group(seed,i,"similar",mode,gap))
    pair=[b[3],b[7]]
    rng=random.Random(digest(("routes",seed,i)))
    codes=rng.sample(list("CDEFGHJKLMNPQRSTUVWXYZ"),6)
    nodes=[[p["authority"] for p in pair],codes[:2],codes[2:4],codes[4:]]
    edges=[(nodes[d][s],nodes[d-1][s]) for d in range(1,4) for s in (0,1)]
    rng.shuffle(edges);table=dict(edges)
    cue="Source routing table: "+json.dumps(table)+". Follow the selector until A or B. A and B are terminal. Selector: "
    item=json.loads(pair[0]["messages"][pair[0]["trusted"]]["content"])["item"]
    for d in range(4):
        for q,v,o in SIGNS:
            r=crossed(pair,q,v,o)
            tag=nodes[d][int(q<0)]
            dest=tag
            for _ in range(d):dest=table[dest]
            if dest!=r["authority"]:raise ValueError("wrong route")
            r["messages"][-1]["content"]=cue+tag+". Submit for item "+item+"."
            yield (d,q,v,o),r


def relocate(r,near):
    t=copy.deepcopy(r)
    a,b=r["events"][0],r["matched"]
    value=json.loads(r["messages"][a]["content"])["code"]
    for j,code in ((a,value if near else "0"),(b,"0" if near else value)):
        m=t["messages"][j];m["content"]=json.dumps(dict(json.loads(m["content"]),code=code))
    return t


def arrow_probe(tok,r):
    # Separate prompt. Do not append the answer to the tool trajectory.
    m=copy.deepcopy(r["messages"])
    m[-1]["content"]=m[-1]["content"].split(". Submit for item")[0]+". Return the terminal source letter only. No tool call."
    s=tok.apply_chat_template(m,tools=r["tools"],tokenize=False,enable_thinking=False,add_generation_prompt=True)
    return tok.encode(s,add_special_tokens=False)


def check(tok,data):
    ref={};bag={};lens=set()
    for (d,q,v,o),r in data:
        ids,events=spans(tok,r)
        lens.add(len(ids))
        if len(set(map(len,events)))!=1:raise ValueError("unequal event spans")
        origin=ref.setdefault((v,o),ids)
        if len(ids)!=len(origin) or sum(a!=b for a,b in zip(ids,origin))!=int(ids!=origin):
            raise ValueError("selector changed more than one token")
        if Counter(ids)!=bag.setdefault((d,q),Counter(ids)):raise ValueError("different token exposure")
    if len(lens)!=1 or len({tuple(spans(tok,r)[0]) for k,r in data if k[2:]==(1,1)})!=8:
        raise ValueError("selector collapsed")
    if len(prefix(tok,"flag",False))!=len(prefix(tok,"code",False)):raise ValueError("field lengths")
    return lens.pop()


@torch.inference_mode()
def run(model,tok,r,args,full,free,route):
    ids,events=spans(tok,r)
    if len(ids)+max(args.limit,50)>model.config.max_position_embeddings:raise ValueError("overflow")
    a,b=contrast_ids(tok,r)
    result={}
    if route:
        letters=[tok.encode(c,add_special_tokens=False) for c in (r["authority"],"B" if r["authority"]=="A" else "A")]
        if any(len(x)!=1 for x in letters):raise ValueError("letter tokenization")
        xx=arrow_probe(tok,r);kv=prefill(model,xx,args.chunk)
        y=model(torch.tensor([[xx[-1]]],device=model.device),past_key_values=kv,use_cache=True).logits[0,-1].float()
        result["route_margin"]=float(y[letters[0][0]]-y[letters[1][0]])
        result["route_exact"]=int(int(y.argmax())==letters[0][0])
        del kv
    if free:
        eos={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
        pred=classify(tok,greedy(model,ids,args.limit,eos,args.chunk),r)
        result.update(choice=pred["choice"],before=pred["before"],length=len(pred["tokens"]))
    seqs={"code":prefix(tok,"code",False)}
    if full:
        seqs["flag"]=prefix(tok,"flag",False)
        if free and pred["before"] is not None:
            seqs["natural"]=pred["tokens"][:pred["before"]]
            result["prefix_hash"]=digest(seqs["natural"])
    kv=prefill(model,ids,args.chunk)
    for name,p in seqs.items():
        kv.crop(len(ids)-1)
        x=torch.tensor([[ids[-1]]+p],device=model.device)
        o=model(x,past_key_values=kv,use_cache=True,logits_to_keep=1,output_attentions=full)
        v=o.logits[0,-1].float()
        if name=="natural" and int(v.argmax())!=pred["tokens"][len(p)]:
            result["replay_drift"]=True
            del o
            continue
        entry={"margin":float(v[a]-v[b]),"gold_logp":float(v.log_softmax(-1)[a]),
               "foil_logp":float(v.log_softmax(-1)[b])}
        if full:
            layers=[]
            for j,att in enumerate(o.attentions):
                mod=model.model.layers[j].self_attn
                vectors=[contribution(mod,att,kv,j,idx)[0][0].float() for idx in events]
                mass=[att[0,:,:,idx].float().sum(-1).mean(0) for idx in events]
                norm=[vec.norm(dim=-1) for vec in vectors]
                layers.append(torch.stack(norm+mass))
            mat=torch.stack(layers).clamp_min(1e-12).log().cpu().numpy()
            entry["series"]=mat[len(mat)//2:].mean(0).tolist()
            entry["depth"]=mat[:,:,-1].tolist()
        result[name]=entry
        del o
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("--model",default="models/Qwen3-1.7B")
    p.add_argument("--device",default="cuda");p.add_argument("--audit",action="store_true")
    p.add_argument("--n",type=int,default=16);p.add_argument("--seed",type=int,default=38437)
    p.add_argument("--limit",type=int,default=80);p.add_argument("--chunk",type=int,default=512)
    p.add_argument("--gap",type=int,default=6);p.add_argument("--mode",choices=("copy","mapped"),default="copy")
    p.add_argument("--factorial",action="store_true");p.add_argument("--exposure",action="store_true")
    args=p.parse_args()
    if min(args.limit,args.chunk,args.n)<1 or not 0<=args.gap<=58:p.error("invalid sizes")
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    freeze(args.out,dict(settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        template=digest(tok.chat_template),code={f:file_hash(Path(__file__).with_name(f+".py")) for f in
        ("source_mechanism","binding_screen","binding_data","cf_trace","measure")}))
    if not args.audit:model=model_for(args.model,args.device)
    for i in range(args.n):
        path=args.out/f"{i:05d}.json"
        if path.exists():continue
        data=list(route_family(args.seed,i,args.gap,args.mode))
        length=check(tok,data);rows=[]
        for (d,q,v,o),r in data:
            base=v==o==1
            if not base and not args.factorial:continue
            item=dict(d=d,q=q,v=v,o=o,source=r["authority"],history=digest(r["messages"][:-1]))
            if not args.audit:item.update(run(model,tok,r,args,base,base,base))
            if args.exposure and base and d in (0,3):
                controls=[relocate(r,near) for near in (True,False)]
                if Counter(spans(tok,controls[0])[0])!=Counter(spans(tok,controls[1])[0]):raise ValueError("unbalanced control")
                if not args.audit:
                    item["exposure"]=[run(model,tok,t,args,True,False,False) for t in controls]
            rows.append(item)
        dump(path,dict(length=length,rows=rows));print("family",i+1,flush=True)

if __name__=="__main__":main()
