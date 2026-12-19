"""D2. Identical first value, different origin. Paired KV transplant with an equal-token placebo."""
import argparse,json,random,copy
from pathlib import Path
from collections import defaultdict
import torch
from transformers import AutoTokenizer
from design import dump,digest,file_hash
from datasets_h123 import tool,call
from binding_screen import freeze,model_for,greedy,decode
from measure import parse
from source_report import summary,read


def problem(seed,i,shared):
    rng=random.Random(digest((seed,i)))
    a,b,c,d=rng.sample("123456789",4)
    values={"A":{"red":a,"blue":c},"B":{"red":a if shared else b,"blue":d}}
    keys=["red","blue","mark"]
    if i%2:keys.reverse()
    tools=[tool("lookup",["source"]),tool("submit",keys)]
    history=[dict(role="system",content="Use the specified source independently for each field. Values are strings. "
            "Submit exactly one call with red, blue and mark. mark must be 0. Output red first, blue second, mark last.")]
    for j,src in enumerate(rng.sample(["A","B"],2)):
        history.extend([dict(role="user",content=f"Read source {src}."),
            dict(role="assistant",content="",tool_calls=[call(j,"lookup",{"source":src})]),
            dict(role="tool",tool_call_id=str(j),content=json.dumps({"source":src,**values[src]}))])
    history.append(dict(role="assistant",content="Ready."))
    return tools,history,values


def build(tok,problem,first,second):
    tools,h,values=problem
    msg=h+[dict(role="user",content=f"For red use {first}. For blue use {second}. Submit now.")]
    text=tok.apply_chat_template(msg,tools=tools,add_generation_prompt=True,tokenize=False,enable_thinking=False)
    def encode(s):return tok.encode(s,add_special_tokens=False)
    ids=encode(text)
    head='<tool_call>\n{"name": "submit", "arguments": {"'
    prior=head+'red": "'+values[first]["red"]+'", "'
    placeholder=head+'mark": "0", "'
    tail='blue": "'
    shared=encode(prior);start=len(encode(head))
    if shared[:start]!=encode(head) or encode(prior+tail)[:len(shared)]!=shared:raise ValueError("token boundary")
    if len(shared)!=len(encode(placeholder)):raise ValueError("unmatched mark")
    gold=dict(tool_name="submit",arguments=dict(red=values[first]["red"],blue=values[second]["blue"],mark="0"))
    codes=[encode(values[src]["blue"]) for src in [second,"B" if second=="A" else "A"]]
    if any(len(k)!=1 for k in codes):raise ValueError("not a single token")
    return dict(ids=ids,first=shared,width=len(shared)-start,
        tail=encode(prior+tail)[len(shared):],mark=encode(placeholder+tail),direct=encode(head+tail),
        truth=codes[0][0],foil=codes[1][0],gold=gold)


def validate(pair,shared):
    a,b=pair
    if (sum(x!=y for x,y in zip(a["ids"],b["ids"]))!=1 or len(a["ids"])!=len(b["ids"]) or
        a["truth"]!=b["truth"] or (a["first"]==b["first"])!=shared or a["width"]>len(a["first"])//2):
        raise ValueError("counterfactual mismatch")


def kv(cache,l):
    if hasattr(cache,"layers"):
        return cache.layers[l].keys,cache.layers[l].values
    return cache.key_cache[l],cache.value_cache[l]


@torch.inference_mode()
def experiment(m,tok,pair,shared,args):
    validate(pair,shared)
    depth=len(m.model.layers)
    def step(x,cache=None):
        if len(x)+(cache.get_seq_length() if cache is not None else 0)>m.config.max_position_embeddings:
            raise ValueError("overflow")
        return m(torch.tensor([x],device=m.device),past_key_values=cache,use_cache=True,logits_to_keep=1)
    def measure(o,p):
        h=o.logits[0,-1].float()
        return float(h[p["truth"]]-h[p["foil"]])
    caches=[step(p["ids"]+p["first"]).past_key_values for p in pair]
    results=[]
    for side,p in enumerate(pair):
        own,donor=caches[side],caches[1-side]
        full=len(p["ids"])+len(p["first"]);w=p["width"]
        # Always restore the recipient before using it as a donor.
        def patch(offset,kind,donate=True):
            own.crop(full)
            keep=[]
            try:
                for l in range(depth):
                    for j,(to,src) in enumerate(zip(kv(own,l),kv(donor,l))):
                        if kind=="K" and j==1 or kind=="V" and j==0:continue
                        idx=slice(full-offset-w,full-offset)
                        keep.append((l,j,idx,to[:,:,idx].clone()))
                        to[:,:,idx].copy_((src if donate else to)[:,:,idx])
                return measure(step(p["tail"],own),p)
            finally:
                own.crop(full)
                for l,j,idx,t in keep:kv(own,l)[j][:,:,idx].copy_(t)
        base=measure(step(p["tail"],own),p);own.crop(full)
        result=dict(red_first=base,blue_first=measure(step(p["ids"]+p["direct"]),p),
                    constant_first=measure(step(p["ids"]+p["mark"]),p))
        if shared:
            if abs(patch(0,"KV",False)-base)>.001:raise ValueError("sham drift")
            for k in ("K","V","KV"):
                result["donor_"+k]=patch(0,k)-base
                result["control_"+k]=patch(w,k)-base
        tokens=greedy(m,p["ids"],args.limit,{tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")},args.chunk)
        raw=decode(tok,tokens)
        result["exact"]=parse(raw,p["gold"])["exact"]
        try:
            obj=json.loads(raw.strip().removeprefix("<tool_call>").removesuffix("</tool_call>").strip())
            d=obj["arguments"]
            if obj["name"]!="submit" or set(d)!={"red","blue","mark"}:raise ValueError()
            result["red_ok"]=int(d["red"]==p["gold"]["arguments"]["red"])
            result["blue_ok"]=int(d["blue"]==p["gold"]["arguments"]["blue"])
            result["red_before_blue"]=int(list(d).index("red")<list(d).index("blue"))
        except (ValueError,KeyError,TypeError):result["invalid"]=True
        results.append(result)
    return results


def report(root):
    a=read(root/"manifest.json")["settings"]
    if a["audit"]:raise ValueError("audit only")
    data=defaultdict(list)
    for i in range(a["n"]):
        for r in read(root/f"{i:05d}.json"):
            match,switch=r["results"]
            tag="equal" if r["shared"] else "different"
            def store(name,v):data[tag+"/"+name].append((i,v))
            for k in ("blue_first","constant_first","red_first","exact"):
                store(k,match[k]-switch[k])
            for key in ("constant_first","blue_first"):
                store("excess_vs_"+key,(match["red_first"]-switch["red_first"])-(match[key]-switch[key]))
            store("valid_pair",int(all("blue_ok" in z for z in (match,switch))))
            if all(z.get("red_ok") and z.get("red_before_blue") for z in (match,switch)):
                store("blue_after_correct_red",match["blue_ok"]-switch["blue_ok"])
            if r["shared"]:
                for k in ("K","V","KV"):
                    h=(switch["donor_"+k]-match["donor_"+k])/2
                    ctrl=(switch["control_"+k]-match["control_"+k])/2
                    store("rescue_"+k,switch["donor_"+k])
                    store("damage_"+k,-match["donor_"+k])
                    store("net_"+k,h-ctrl)
                    store("placebo_"+k,ctrl)
    dump(root/"effects.json",{k:summary(v) for k,v in data.items()})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("--model",default="models/Qwen3-1.7B")
    p.add_argument("--seed",type=int,default=19417);p.add_argument("--n",type=int,default=24)
    p.add_argument("--device",default="cuda");p.add_argument("--chunk",type=int,default=512)
    p.add_argument("--limit",type=int,default=80);p.add_argument("--audit",action="store_true")
    p.add_argument("--cached",action="store_true")
    a=p.parse_args()
    if a.cached:return report(a.out)
    if min(a.n,a.chunk,a.limit)<1:p.error("positive sizes required")
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    freeze(a.out,dict(settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                     code=file_hash(__file__),template=digest(tok.chat_template)))
    if not a.audit:m=model_for(a.model,a.device)
    for i in range(a.n):
        f=a.out/f"{i:05d}.json"
        if f.exists():continue
        rows=[]
        for shared in (True,False):
            task=problem(a.seed,i,shared)
            for second in ("A","B"):
                pair=[build(tok,task,s,second) for s in (second,"B" if second=="A" else "A")]
                validate(pair,shared)
                if not a.audit:rows.append(dict(shared=shared,second=second,results=experiment(m,tok,pair,shared,a)))
        dump(f,rows);print("carry",i+1,flush=True)
    if not a.audit:report(a.out)

if __name__=="__main__":main()
