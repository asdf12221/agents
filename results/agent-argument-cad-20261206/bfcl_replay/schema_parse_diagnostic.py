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
    generated=model.generate(**batch,max_new_tokens=144,do_sample=True,temperature=0.8,
             top_p=0.95,top_k=None,return_dict_in_generate=True,output_scores=True,
             pad_token_id=tok.pad_token_id)
    tail=generated.sequences[:,batch.input_ids.size(1):]
    valid=tail.ne(tok.pad_token_id)
    logs=model.compute_transition_scores(generated.sequences,generated.scores,normalize_logits=True)
    scores=logs.masked_fill(~valid,0).sum(-1)/valid.sum(-1).clamp_min(1)
    answers=tok.batch_decode(tail,skip_special_tokens=True)
    for index,row in enumerate(rows):
        start=index*k
        gold=normalize(row["args"])
        current=answers[start:start+k]
        candidates=[parse(text,gold.keys()) for text in current]
        categories=[]
        for text,tokens in zip(current, valid.sum(-1)[start:start+k].tolist(),strict=True):
            try:
                obj, _=json.JSONDecoder().raw_decode(text.strip())
            except ValueError:
                categories.append("max_length_and_invalid_json" if tokens==144 else "invalid_json")
                continue
            if not isinstance(obj,dict):
                category="not_object"
            elif obj.keys()==gold.keys():
                category="requested_keys"
            elif set(obj)>set(gold):
                category="extra_keys"
            elif set(obj)<set(gold):
                category="missing_keys"
            else:
                category="wrong_keys"
            categories.append(category)
        record={n:row[n] for n in ("id","split","turn","step","tool")}
        record.update({"truth":gold,"pool":candidates,"selected":select_call(candidates,scores[start:start+k].tolist()),
                       "mode":mode,"token_count":valid.sum(-1)[start:start+k].tolist(),"categories":categories})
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
    all_ref=[json.loads(l) for l in (args.out.parent/"repeat_schema_order.jsonl").open()]
    ref_invalid={(r["id"],r["turn"],r["step"]) for r in all_ref if all(x is None for x in r["pool"])}
    rows=[r for r in rows if (r["id"],r["turn"],r["step"]) in ref_invalid]
    rows.sort(key=lambda r:len(conversation(tok,r)))
    with args.out.open("x") as stream:
        for i in range(0,len(rows),3):
            score_batch(model,tok,rows[i:i+3],args.mode,8,stream)


if __name__=="__main__":
    main()
