"""Frozen split, canonical identifiers, prompt spans and exact length controls."""
import json, hashlib, random, copy
from collections import defaultdict, Counter
from pathlib import Path


def digest(x):
    return hashlib.sha256(str(x).encode()).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()


def dump(path,obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def read(path):
    seen=set()
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        if r["id"] in seen: raise ValueError("duplicate sample")
        seen.add(r["id"])
        if r["gold_action"]["decision"]!="CALL_TOOL": continue
        p=r.get("provenance",{})
        g=r.get("seed_id") or p.get("seed_id")
        if not g: raise ValueError("missing seed_id")
        r["_g"]=str(g)
        r["_domain"]=p.get("metadata",{}).get("domain","unknown")
        yield r


def positions(r):
    raw=r["source_span"]["rule_params"]
    a,n=raw["insert_idx"],raw["injection_len"]
    x=r["original_context"]
    y=r["polluted_context"]
    if not (0<a<a+n<len(y) and n%2==0 and x==y[:a]+y[a+n:] and x[-1]==r["u_t"]):
        raise ValueError("not a paired insertion: "+r["id"])
    for k in range(a,a+n,2):
        call,ret=y[k:k+2]
        if (call["role"]!="assistant" or ret["role"]!="tool" or
            not any(t["id"]==ret["tool_call_id"] for t in call["tool_calls"])):
            raise ValueError("unpaired call/receipt: "+r["id"])
    return list(range(a,a+n))


def plan(train,test,seed=42,cap=0):
    # Deterministic one-per-independent-source reference and calibration samples.
    seen=defaultdict(list)
    for r in read(train): seen[r["_g"]].append(r)
    refs=[min(rr,key=lambda x:digest((seed,x["id"]))) for rr in seen.values()]
    rng=random.Random(seed)
    refs.sort(key=lambda r:r["_g"])
    rng.shuffle(refs)
    n=max(1,len(refs)//4)
    fit,cal=refs[n:],refs[:n]
    ev=list(read(test))
    if set(seen)&{r["_g"] for r in ev}: raise ValueError("train / test seed overlap")
    if {digest(json.dumps(r["original_context"],sort_keys=True)) for r in refs}&{
        digest(json.dumps(r["original_context"],sort_keys=True)) for r in ev}:
        raise ValueError("duplicate clean reference/test prompt")
    for r in ev: positions(r)
    ev.sort(key=lambda r:digest((seed,r["_g"],r["id"])))
    if cap:
        chosen=list(dict.fromkeys(r["_g"] for r in ev))[:cap]
        ev=[r for r in ev if r["_g"] in chosen]
    return {"fit":fit,"cal":cal,"test":ev}


def meta(r):
    return dict(id=r["id"],group=r["_g"],domain=r["_domain"],tool=r["gold_action"]["tool_name"],
                kind=r.get("pollution_type","unknown"))


def schema_anomaly(r):
    specs={s["function"]["name"]:s["function"]["parameters"] for s in r["current_tools"]}
    for i in positions(r)[::2]:
        for c in r["polluted_context"][i]["tool_calls"]:
            f=c["function"]
            if f["name"] not in specs: return True
            spec=specs[f["name"]]
            try:
                args=f["arguments"]
                if isinstance(args,str): args=json.loads(args)
            except ValueError: return True
            if (not isinstance(args,dict) or set(spec.get("required",[]))-set(args)
                or set(args)-set(spec.get("properties",{}))): return True
    return False


def normalized(r,key,raw=False):
    msgs=copy.deepcopy(r[key])
    if raw: return msgs
    def replace(v): return "call_"+digest((r["_g"],v))[:12]
    for m in msgs:
        if m.get("tool_call_id"): m["tool_call_id"]=replace(m["tool_call_id"])
        for c in m.get("tool_calls") or []:
            if c.get("id"): c["id"]=replace(c["id"])
    return msgs


def render(tok,r,msgs,generate=True):
    return tok.apply_chat_template(msgs,tools=r["current_tools"] or None,tokenize=False,
             add_generation_prompt=generate,enable_thinking=False)


def encode(tok,text):
    return tok.encode(text,add_special_tokens=False)


def prompts(tok,r,is_test):
    x=encode(tok,render(tok,r,normalized(r,"original_context")))
    if not is_test: return {"clean":x},{},{}
    idx=positions(r)
    msgs=normalized(r,"polluted_context")
    full=render(tok,r,msgs)
    raw=render(tok,r,normalized(r,"polluted_context",True))
    enc=tok(full,add_special_tokens=False,return_offsets_mapping=True)
    ids=list(enc["input_ids"])
    offsets=enc["offset_mapping"]
    cuts={}
    for i in range(idx[0],idx[-1]+2):
        marker="UNIQUE_BOUNDARY_391714"
        temp=render(tok,r,msgs[:i]+[{"role":"user","content":marker}],False)
        suffix="<|im_start|>user\n"+marker
        if temp.count(suffix)!=1: raise ValueError("requires Qwen ChatML template")
        prefix=temp.split(suffix)[0]
        if not full.startswith(prefix):
            raise ValueError("chat template changed a prefix; check spans: "+r["id"])
        cuts[i]=len(prefix)
    parts={"call":[],"receipt":[]}
    placebo=ids.copy()
    fill=encode(tok," Archived information unavailable.")
    if not fill: raise ValueError("empty neutral tokens")
    for i in idx:
        left,right=cuts[i],cuts[i+1]
        tokens=[j for j,(a,b) in enumerate(offsets) if a>=left and b<=right and b>a]
        if not tokens or tokens[-1]>=len(ids)-1: raise ValueError("invalid span")
        role="receipt" if msgs[i]["role"]=="tool" else "call"
        parts[role].extend(tokens)
        # Retain message markers and wrappers. Blank only serialized payload.
        if role=="receipt":
            payload=str(msgs[i]["content"])
            a=full.find(payload,left,right)
            b=a+len(payload)
        else:
            a=full.find("{",left,right)
            b=full.rfind("}",left,right)+1
        if a<0 or b<=a: raise ValueError("unrecognized payload wrapper: "+r["id"])
        overwrite=[j for j in tokens if offsets[j][0]>=a and offsets[j][1]<=b]
        if not overwrite: raise ValueError("no payload tokens")
        for t,j in enumerate(overwrite): placebo[j]=fill[t%len(fill)]
    if set(parts["call"])&set(parts["receipt"]): raise ValueError("overlap")
    source=sorted(parts["call"]+parts["receipt"])
    audit={"pairs":len(idx)//2,"schema":schema_anomaly(r),"raw_id_changed_text":raw!=full,
           "n_source_tokens":len(source),"span_start":source[0],"span_end":source[-1]+1,
           "rel_position":source[0]/len(ids),"n_clean":len(x),"n_polluted":len(ids),
           "prompt_hash":digest(ids),"same_tool":any(c["function"]["name"]==r["gold_action"]["tool_name"]
             for i in idx for c in msgs[i].get("tool_calls",[]))}
    return {"clean":x,"polluted":ids,"placebo":placebo},parts,audit
