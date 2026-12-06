"""Evaluate record isolation on single-row WikiSQL questions with matched record orders."""
import argparse
import json
import re
import random
from pathlib import Path
import tarfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def key(value):
    return str(value).strip().casefold()


def cases(archive):
    with tarfile.open(archive) as data:
        tables = {r["id"]:r for r in map(json.loads,data.extractfile("data/test.tables.jsonl"))}
        queries = list(map(json.loads,data.extractfile("data/test.jsonl")))
    random.Random(3343).shuffle(queries)
    seen=set()
    for query in queries:
        tid=query["table_id"]
        table=tables[tid]
        gold=query["sql"]
        if tid in seen or gold["agg"]!=0 or not gold["conds"] or any(op!=0 for _,op,_ in gold["conds"]):
            continue
        rows=table["rows"]
        if not 6<=len(rows)<=14 or not 2<=len(table["header"])<=9:
            continue
        good=[i for i,row in enumerate(rows) if all(key(row[c])==key(v) for c,_,v in gold["conds"])]
        if len(good)!=1:
            continue
        target=good[0]
        col=gold["sel"]
        answer=rows[target][col]
        if sum(key(row[col])==key(answer) for row in rows)!=1:
            continue
        unique=list(dict.fromkeys(key(r[col]) for i,r in enumerate(rows) if i!=target))
        if len(unique)<3 or max(map(len,unique+[key(answer)]))>100:
            continue
        seen.add(tid)
        yield query,table,target,answer,unique


def serialized_rows(table, row_order, numbered):
    return [
        (f"Record {number+1}: " if numbered else "")+
        json.dumps(dict(zip(table["header"],table["rows"][index])),ensure_ascii=False)
        for number,index in enumerate(row_order)
    ]


def prompt_for(tokenizer, query, table, order, choices, numbered):
    lines=serialized_rows(table,order,numbered)
    blocks="\n".join(lines)
    user= (
        "Answer from the records below. Each line is a distinct record. "
        "Choose an option and reply with its letter only.\nRecords:\n"
        +blocks+"\nQuestion: "+query["question"]
        +"\nReturn the value in column: "+table["header"][query["sql"]["sel"]]
        +"\nOptions: "+", ".join(f"{k} = {v}" for k,v in choices.items())
    )
    rendered=tokenizer.apply_chat_template(
        [{"role":"user","content":user}], tokenize=False, add_generation_prompt=True,enable_thinking=False)
    offset=rendered.index(blocks)
    spans=[]
    for line in lines:
        spans.append((offset,offset+len(line)))
        offset+=len(line)+1
    return rendered,spans


def masks(offsets,spans,device,dtype):
    n=len(offsets)
    mask=torch.full((n,n),torch.finfo(dtype).min,device=device,dtype=dtype).triu_(diagonal=1)
    causal=mask.clone()
    token_spans=[
        [i for i,(a,b) in enumerate(offsets) if b>start and a<end]
        for start,end in spans
    ]
    flat=[i for block in token_spans for i in block]
    assert len(flat)==len(set(flat)) and all(token_spans)
    for current in range(1,len(token_spans)):
        dst=torch.tensor(token_spans[current],device=device)
        previous=torch.tensor([i for block in token_spans[:current] for i in block],device=device)
        mask[dst[:,None],previous[None,:]]=torch.finfo(dtype).min
    positions=torch.arange(n,device=device)
    aligned=positions.clone()
    shared_start=token_spans[0][0]
    max_width=max(len(x) for x in token_spans)
    for block in token_spans:
        aligned[block]=torch.arange(shared_start,shared_start+len(block),device=device)
    tail=token_spans[-1][-1]+1
    aligned[tail:]-=tail-shared_start-max_width
    return causal[None,None,:,:],mask[None,None,:,:],aligned[None]


@torch.inference_mode()
def scores(model, tokenizer, query, table, order, choices, letter_tokens, check):
    result={}
    for numbered in (False,True):
        prompt,spans=prompt_for(tokenizer,query,table,order,choices,numbered)
        encoding=tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True)
        ids=torch.tensor([encoding.input_ids],device=model.device)
        if numbered:
            logits=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1]
            result["numbered"]=logits[letter_tokens].float().tolist()
            continue
        native,isolated,aligned=masks(encoding.offset_mapping,spans,model.device,model.dtype)
        for arm,mask,positions in (
            ("native",native,None),("isolated",isolated,None),("isolated_reset",isolated,aligned)
        ):
            logits=model(input_ids=ids,attention_mask=mask,position_ids=positions,use_cache=False,
                          logits_to_keep=1).logits[0,-1]
            result[arm]=logits[letter_tokens].float().tolist()
            if check and arm=="native":
                ref=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1]
                torch.testing.assert_close(logits.float(),ref.float(),atol=0.075,rtol=0.012)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,device_map={"":"cuda:0"},
            dtype=torch.bfloat16,local_files_only=True,attn_implementation="eager").eval()
    with args.output.open("x") as out:
        for num,(query,table,target,answer,others) in enumerate(cases(args.data)):
            if num==96:
                break
            rng=random.Random(num+639)
            vals=[key(answer),*rng.sample(others,min(5,len(others)))]
            rng.shuffle(vals)
            choices=dict(zip("ABCDEF",vals))
            answer_index=vals.index(key(answer))
            tokens=[tokenizer.encode(letter,add_special_tokens=False)[0] for letter in choices]
            order=[i for i in range(len(table["rows"])) if i!=target]
            rng.shuffle(order)
            first=[target,*order]
            last=[*order,target]
            first_scores=scores(model,tokenizer,query,table,first,choices,tokens,num==0)
            last_scores=scores(model,tokenizer,query,table,last,choices,tokens,num==0)
            out.write(json.dumps({"table_id":table["id"],"answer":answer_index,"n_choices":len(vals),
                                  "first":first_scores,"last":last_scores})+"\n")
            out.flush()


if __name__=="__main__":
    main()
