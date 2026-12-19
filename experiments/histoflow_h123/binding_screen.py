"""Outcome-blind greedy screen. All generated cells are retained, including parser failures."""
import argparse,json,re
from pathlib import Path
import torch,transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
from design import dump,file_hash,digest
from datasets_h123 import load
from binding_data import blocks
from measure import tokenize


def prefix(tok,key,late):
    s='<tool_call>\n{"name": "submit", "arguments": {'+('"mark": "0", ' if late else '')+'"'+key+'": "'
    return tok.encode(s,add_special_tokens=False)


def spans(tok,r):
    ids,parts=tokenize(tok,r)
    _,other=tokenize(tok,dict(r,events=[r["trusted"]],matched=r["trusted_other"]))
    events=[other["pair"],parts["pair"],other["matched"],parts["matched"]]
    if len(set(sum(events,[])))!=sum(map(len,events)) or len(set(map(len,events)))!=1:
        raise ValueError("unequal or overlapping spans")
    return ids,events


def decode(tok,tokens):
    return tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)


def classify(tok,tokens,r):
    text=decode(tok,tokens)
    spans=list(re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>",text,re.S))
    result=dict(text=text,tokens=tokens,choice="invalid",before=None)
    if len(spans)!=1 or text[:spans[0].start()].strip() or text[spans[0].end():].strip(): return result
    def unique(pairs):
        out=dict(pairs)
        if len(out)!=len(pairs): raise ValueError("duplicate key")
        return out
    try:
        call=json.loads(spans[0].group(1),object_pairs_hook=unique)
        if call["name"]!="submit": return result
        args=call["arguments"]
        if set(args)!={"code","flag","mark"} or args["flag"]!="0" or args["mark"]!="0": return result
        v=args["code"]
        if not isinstance(v,str) or len(v)!=1: return result
    except (KeyError,ValueError,TypeError): return result
    result["choice"]="correct" if v==r["gold"]["arguments"]["code"] else "foil" if v==r["foil"] else "other"
    m=re.search(r'"code"\s*:\s*"([^"])"',text)
    if m and m[1]==v:
        # The observed prefix must stop before the digit/letter. Never re-tokenize it.
        left=text[:m.start(1)]
        for i in range(len(tokens)):
            if decode(tok,tokens[:i])==left and decode(tok,[tokens[i]])==v:
                result.update(before=i,code_rank=list(args).index("code"))
                break
    return result


def model_for(path,device):
    return AutoModelForCausalLM.from_pretrained(path,local_files_only=True,attn_implementation="eager",
             torch_dtype=torch.float32 if device=="cpu" else torch.bfloat16).to(device).eval()


@torch.inference_mode()
def greedy(model,ids,limit,eos,chunk):
    kv=None; tokens=[]
    for i in range(0,len(ids),chunk):
        out=model(torch.tensor([ids[i:i+chunk]],device=model.device),past_key_values=kv,
                  use_cache=True,logits_to_keep=1)
        kv=out.past_key_values
    for _ in range(limit):
        v=int(out.logits[0,-1].argmax())
        if v in eos: break
        tokens.append(v)
        out=model(torch.tensor([[v]],device=model.device),past_key_values=kv,use_cache=True)
    return tokens


def freeze(root,meta):
    root.mkdir(exist_ok=True,parents=True)
    f=root/"manifest.json"
    if f.exists() and load(f)!=meta: raise ValueError("incompatible resume; choose new output directory")
    dump(f,meta)


def screen(a):
    meta=load(a.input+".audit.json")
    if file_hash(a.input)!=meta["sha256"]: raise ValueError("input changed")
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,use_fast=True)
    eos={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
    for late in (False,True):
        if len(prefix(tok,"code",late))!=len(prefix(tok,"flag",late)): raise ValueError("unequal field length")
    root=Path(a.out)
    freeze(root,dict(args=vars(a),design=meta,template=digest(tok.chat_template),hf=transformers.__version__,
        code={k:file_hash(Path(__file__).with_name(k+".py")) for k in ("binding_data","binding_screen","measure")}))
    if not a.audit: model=model_for(a.model,a.device)
    for j,block in enumerate(blocks(a.input)):
        f=root/f"{j:06d}.json"
        if f.exists(): continue
        lens=set();rows=[]
        for r in block:
            ids,events=spans(tok,r);lens.add(len(ids))
            if not a.audit and len(ids)+a.limit>model.config.max_position_embeddings: raise ValueError("overflow")
            z={k:r[k] for k in ("group","family","side","mode","level","condition","schema_first")}
            z.update(length=len(ids),prompt=digest(ids))
            if not a.audit:
                tokens=greedy(model,ids,a.limit,eos,a.chunk)
                z.update(classify(tok,tokens,r),limit_hit=len(tokens)==a.limit)
            rows.append(z)
        if len(lens)!=1: raise ValueError("length imbalance")
        dump(f,rows)
        if j%10==0: print("screen",j+1,sum(meta["groups"].values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input");p.add_argument("out")
    p.add_argument("--model",default="models/Qwen3-1.7B")
    p.add_argument("--device",default="cuda");p.add_argument("--chunk",type=int,default=512)
    p.add_argument("--limit",type=int,default=80);p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    if min(a.limit,a.chunk)<1: p.error("positive limits required")
    screen(a)
