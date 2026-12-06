"""Generate the greedy reference for the sampled-call comparisons."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from call_mbr import conversation, normalize, parse, prepare


@torch.inference_mode()
def run(model,tok,examples,out):
    context=tok([r["text"] for r in examples],return_tensors="pt",padding=True,
                add_special_tokens=False).to(model.device)
    generated=model.generate(**context,max_new_tokens=76,do_sample=False,
                             pad_token_id=tok.pad_token_id,temperature=None,top_p=None,top_k=None)
    texts=tok.batch_decode(generated[:,context.input_ids.size(1):],skip_special_tokens=True)
    for row,text in zip(examples,texts,strict=True):
        candidate=parse(text,row["args"].keys())
        record={n:row[n] for n in ("id","split","turn","step","tool")}
        record.update({"truth":normalize(row["args"]),"candidate":candidate})
        out.write(json.dumps(record,ensure_ascii=False)+"\n")
    out.flush()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    model=AutoModelForCausalLM.from_pretrained(args.model,device_map={"":"cuda:0"},
                    local_files_only=True,dtype=torch.bfloat16).eval()
    tok=AutoTokenizer.from_pretrained(args.model,padding_side="left",local_files_only=True)
    examples=prepare(args.data,"base",56)+prepare(args.data,"long_context",56)
    for r in examples:
        r["text"]=conversation(tok,r)
    examples.sort(key=lambda r:len(r["text"]))
    with args.out.open("x") as output:
        for offset in range(0,len(examples),12):
            run(model,tok,examples[offset:offset+12],output)


if __name__=="__main__":
    main()
