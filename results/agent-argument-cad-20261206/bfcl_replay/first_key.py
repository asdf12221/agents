"""Intervene on the first JSON key while keeping the input schema byte-identical."""
import argparse
import json
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from call_mbr import conversation, normalize, parse, prepare, select_call


def prefix_sequence(keys,mode,k,seed):
    if mode=="fixed":
        return [keys[0]]*k
    others=list(keys[1:])
    random.Random(seed).shuffle(others)
    order=(keys[0],*others)
    return [order[i%len(order)] for i in range(k)]


@torch.inference_mode()
def batch_run(model,tok,rows,mode,stream,k):
    prompts=[]
    prefixes=[]
    for row in rows:
        prompt=conversation(tok,row)
        first_keys=prefix_sequence(tuple(row["args"]),mode,k,int(row["id"].rsplit("_",1)[1])+878)
        for key in first_keys:
            prefix="{"+json.dumps(key,ensure_ascii=False)+":"
            prefixes.append(prefix)
            prompts.append(prompt+prefix)
    batch=tok(prompts,add_special_tokens=False,return_tensors="pt",padding=True).to(model.device)
    pred=model.generate(**batch,max_new_tokens=140,do_sample=True,temperature=0.8,
        top_p=0.95,top_k=None,pad_token_id=tok.pad_token_id,
        return_dict_in_generate=True,output_scores=True)
    tail=pred.sequences[:,batch.input_ids.size(1):]
    valid=tail.ne(tok.pad_token_id)
    lp=torch.zeros(tail.shape[0],device=tail.device)
    for index,step in enumerate(pred.scores):
        next_log=step.gather(1,tail[:,index:index+1]).squeeze(1)-torch.logsumexp(step,dim=1)
        lp+=next_log.masked_fill(~valid[:,index],0)
    lp/=valid.sum(-1).clamp_min(1)
    decoded=tok.batch_decode(tail,skip_special_tokens=True)
    for index,row in enumerate(rows):
        start=index*k
        truth=normalize(row["args"])
        calls=[parse(prefixes[i]+decoded[i],truth.keys()) for i in range(start,start+k)]
        logp=lp[start:start+k].tolist()
        record={n:row[n] for n in ("id","split","turn","step","tool")}
        record.update({"truth":truth,"pool":calls,"selected":select_call(calls,logp),
                       "mode":mode,"token_count":valid.sum(-1)[start:start+k].tolist()})
        stream.write(json.dumps(record,ensure_ascii=False)+"\n")
    stream.flush()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--mode",choices=("fixed","varied"),required=True)
    args=p.parse_args()
    torch.manual_seed(4461)
    tok=AutoTokenizer.from_pretrained(args.model,padding_side="left",local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,device_map={"":"cuda:0"},
                     dtype=torch.bfloat16,local_files_only=True).eval()
    rows=prepare(args.data,"base",24)+prepare(args.data,"long_context",24)
    rows.sort(key=lambda r:len(conversation(tok,r)))
    with args.out.open("x") as out:
        for i in range(0,len(rows),3):
            batch_run(model,tok,rows[i:i+3],args.mode,out,8)


if __name__=="__main__":
    main()
