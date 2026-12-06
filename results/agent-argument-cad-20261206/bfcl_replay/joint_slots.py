"""Test shared-context single-slot versus joint-slot argument generation."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from argument_eval import select


def pairs(path):
    groups=defaultdict(list)
    for r in map(json.loads,path.open()):
        groups[(r["id"],r["turn"],r["step"])].append(r)
    return [x for x in groups.values() if len(x)==2]


def prompt_for(tok, fields, context, joint, evidence_hint):
    lead=("Fill the requested arguments of the upcoming tool from the recorded interaction. "
          "Output one JSON object with the requested keys only.")
    if evidence_hint:
        lead+=" Bind each value to the user constraint for that field before writing the JSON."
    return tok.apply_chat_template([{
        "role":"user",
        "content":lead+"\n"+context+"\nRequested fields and schemas:\n"+
                  json.dumps({f["field"]:f["schema"] for f in fields},ensure_ascii=False),
    }],tokenize=False,add_generation_prompt=True,enable_thinking=False)


def normalize(value):
    return str(value).strip().casefold()


@torch.inference_mode()
def infer(model,tok,group):
    batch=tok([r["text"] for r in group],add_special_tokens=False,return_tensors="pt",
              padding=True).to(model.device)
    result=model.generate(**batch,max_new_tokens=46,do_sample=False,
                          pad_token_id=tok.pad_token_id,temperature=None,top_p=None,top_k=None)
    for row, raw in zip(group,tok.batch_decode(result[:,batch.input_ids.size(1):],
                                              skip_special_tokens=True),strict=True):
        try:
            parsed,_=json.JSONDecoder().raw_decode(raw.strip())
        except ValueError:
            parsed={}
        row["guess"]={k:normalize(parsed.get(k)) for k in row["fields"]} if isinstance(parsed,dict) else {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    tok=AutoTokenizer.from_pretrained(args.model,padding_side="left",local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,device_map={"":"cuda:0"},
                    dtype=torch.bfloat16,local_files_only=True).eval()
    examples=[]
    for a,b in pairs(args.data):
        fields=[a,b]
        chosen=sorted(set(select(a,tok,3)["bm25"]+select(b,tok,3)["bm25"]))
        events=[r["role"]+": "+tok.decode(tok.encode(r["content"],add_special_tokens=False)[-320:])
                for r in a["history"] if r["role"] in ("user","assistant")]
        returns=["Tool "+name+" returned: "+text for _,name,text in chosen]
        context="\n".join(events+returns)+f"\nUpcoming tool: {a['tool']}"
        key=(a["id"],a["turn"],a["step"])
        for arm, sets in (("independent", [[a],[b]]),("joint",[fields]),("joint_bind",[fields])):
            for rs in sets:
                examples.append({"key":key,"arm":arm,
                    "fields":{r["field"]:normalize(r["truth"]) for r in rs},
                    "text":prompt_for(tok,rs,context,arm!="independent",arm=="joint_bind")})
    examples.sort(key=lambda r:len(r["text"]))
    with args.out.open("x") as output:
        for offset in range(0,len(examples),12):
            batch=examples[offset:offset+12]
            infer(model,tok,batch)
            for r in batch:
                output.write(json.dumps({k:v for k,v in r.items() if k!="text"})+"\n")
            output.flush()


if __name__=="__main__":
    main()
