"""Compare repeat sampling and schema-order sampling with the same per-call budget."""
import argparse
import itertools
import json
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from call_mbr import conversation, normalize, parse, prepare, select_call


def prompt_orders(row, mode, k, rand):
    keys=tuple(row["args"])
    if mode=="repeat":
        return [keys]*k
    alternatives=list(itertools.permutations(keys))
    alternatives.remove(keys)
    rand.shuffle(alternatives)
    return [keys]+[alternatives[i%len(alternatives)] for i in range(k-1)]


@torch.inference_mode()
def score_batch(model,tok,rows,mode,k,stream):
    texts=[]
    for row in rows:
        rand=random.Random(551+int(row["id"].rsplit("_",1)[1]))
        for order in prompt_orders(row,mode,k,rand):
            candidate={**row,"args":{name:row["args"][name] for name in order}}
            texts.append(conversation(tok,candidate))
    batch=tok(texts,return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
    generated=model.generate(**batch,max_new_tokens=144,do_sample=True,temperature=1.15,
             top_p=0.95,top_k=None,return_dict_in_generate=True,output_scores=True,
             pad_token_id=tok.pad_token_id)
    tail=generated.sequences[:,batch.input_ids.size(1):]
    valid=tail.ne(tok.pad_token_id)
    scores=torch.zeros(tail.shape[0],device=model.device)
    for index,step in enumerate(generated.scores):
        log_prob=step.gather(1,tail[:,index:index+1]).squeeze(1)-torch.logsumexp(step,dim=1)
        scores+=log_prob.masked_fill(~valid[:,index],0)
    scores/=valid.sum(-1).clamp_min(1)
    answers=tok.batch_decode(tail,skip_special_tokens=True)
    for index,row in enumerate(rows):
        start=index*k
        gold=normalize(row["args"])
        candidates=[parse(text,gold.keys()) for text in answers[start:start+k]]
        record={n:row[n] for n in ("id","split","turn","step","tool")}
        record.update({"truth":gold,"pool":candidates,"selected":select_call(candidates,scores[start:start+k].tolist()),
                       "mode":mode,"token_count":valid.sum(-1)[start:start+k].tolist()})
        stream.write(json.dumps(record,ensure_ascii=False)+"\n")
    stream.flush()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--mode",choices=("repeat","permuted"),required=True)
    args=p.parse_args()
    torch.manual_seed(4461)
    tok=AutoTokenizer.from_pretrained(args.model,padding_side="left",local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,device_map={"":"cuda:0"},
                      dtype=torch.bfloat16,local_files_only=True).eval()
    rows=prepare(args.data,"base",24)+prepare(args.data,"long_context",24)
    rows.sort(key=lambda r:len(conversation(tok,r)))
    with args.out.open("x") as stream:
        for i in range(0,len(rows),3):
            score_batch(model,tok,rows[i:i+3],args.mode,8,stream)


if __name__=="__main__":
    main()
