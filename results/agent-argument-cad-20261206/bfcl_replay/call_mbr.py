"""Compare call-level self-consistency and slot-utility MBR on shared samples."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from argument_eval import select


def prepare(path, split, limit):
    eligible=[r for r in map(json.loads,path.open())
              if r["split"]==split and 2<=len(r["args"])<=6]
    rng=random.Random(17117 if split=="base" else 22122)
    rng.shuffle(eligible)
    by_case={}
    for r in sorted(eligible,key=lambda row:len(row["args"])<3):
        by_case.setdefault(r["id"],r)
    return list(by_case.values())[:limit]


def conversation(tok,row):
    fields={k:row["properties"].get(k,{}) for k in row["args"]}
    pseudo={**row,"field":" ".join(fields),"schema":{
        "description":" ".join(str(d.get("description","")) for d in fields.values())}}
    context=select(pseudo,tok,4)["bm25"]
    msgs=[r["role"]+": "+tok.decode(tok.encode(r["content"],add_special_tokens=False)[-340:])
          for r in row["history"] if r["role"] in ("user","assistant")]
    context=[f"Tool {name} returned: {text}" for _,name,text in context]
    text=("Complete the next call using prior user requests and recorded tool responses. "
          "Return a single JSON object with exactly the requested argument keys.\n"+
          "\n".join(msgs+context)+f"\nTool: {row['tool']}\nArguments: "+
          json.dumps(fields,ensure_ascii=False))
    return tok.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                   add_generation_prompt=True,enable_thinking=False)


def normalize(obj):
    return {k:v.strip().casefold() if isinstance(v,str) else v for k,v in obj.items()}


def parse(text,fields):
    try:
        value,_=json.JSONDecoder().raw_decode(text.strip())
    except ValueError:
        return None
    return normalize(value) if isinstance(value,dict) and value.keys()==fields else None


def serial(call):
    return json.dumps(call,sort_keys=True,ensure_ascii=False)


def utility(a,b):
    return sum(serial({k:v})==serial({k:b[k]}) for k,v in a.items())/len(a)


def select_call(pool, scores):
    valid=[i for i,r in enumerate(pool) if r is not None]
    if not valid:
        return {name:None for name in ("best_logp","whole_vote","field_vote","mbr")}
    votes=Counter(serial(pool[i]) for i in valid)
    best=pool[max(valid,key=lambda i:scores[i])]
    whole=pool[max(valid,key=lambda i:(votes[serial(pool[i])],scores[i]))]
    mbr=pool[max(valid,key=lambda i:(
        sum(utility(pool[i],pool[j]) for j in valid),scores[i]))]
    field_choice={}
    for key in best:
        count=Counter(serial({key:pool[i][key]}) for i in valid)
        winner=max(valid,key=lambda i:(count[serial({key:pool[i][key]})],scores[i]))
        field_choice[key]=pool[winner][key]
    return {"best_logp":best,"whole_vote":whole,"field_vote":field_choice,"mbr":mbr}


@torch.inference_mode()
def run_batch(model,tok,samples,stream,k):
    inputs=tok([r["text"] for r in samples],return_tensors="pt",padding=True,
               add_special_tokens=False).to(model.device)
    pred=model.generate(**inputs,max_new_tokens=76,do_sample=True,temperature=0.8,top_p=0.95,
        top_k=None,num_return_sequences=k,return_dict_in_generate=True,output_scores=True,
        pad_token_id=tok.pad_token_id)
    generated=pred.sequences[:,inputs.input_ids.shape[1]:]
    ll=model.compute_transition_scores(pred.sequences,pred.scores,normalize_logits=True)
    valid=generated.ne(tok.pad_token_id)
    likelihood=(ll*valid).sum(-1)/valid.sum(-1).clamp_min(1)
    decoded=tok.batch_decode(generated,skip_special_tokens=True)
    for idx,row in enumerate(samples):
        start=idx*k
        truths=normalize(row["args"])
        pool=[parse(raw,truths.keys()) for raw in decoded[start:start+k]]
        selected=select_call(pool,likelihood[start:start+k].tolist())
        record={n:row[n] for n in ("id","split","turn","step","tool")}
        record.update({"truth":truths,"pool":pool,"selected":selected,
                       "token_count":[int(x) for x in valid.sum(-1)[start:start+k].tolist()]})
        stream.write(json.dumps(record,ensure_ascii=False)+"\n")
    stream.flush()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--split",required=True)
    p.add_argument("--n",type=int,default=56)
    p.add_argument("--k",type=int,default=8)
    args=p.parse_args()
    model=AutoModelForCausalLM.from_pretrained(args.model,device_map={"":"cuda:0"},
                         local_files_only=True,dtype=torch.bfloat16).eval()
    tok=AutoTokenizer.from_pretrained(args.model,padding_side="left",local_files_only=True)
    torch.manual_seed(31377 if args.split=="base" else 2121)
    rows=prepare(args.data,args.split,args.n)
    for r in rows:
        r["text"]=conversation(tok,r)
    rows.sort(key=lambda r:len(r["text"]))
    with args.output.open("x") as stream:
        for offset in range(0,len(rows),3):
            run_batch(model,tok,rows[offset:offset+3],stream,args.k)


if __name__=="__main__":
    main()
