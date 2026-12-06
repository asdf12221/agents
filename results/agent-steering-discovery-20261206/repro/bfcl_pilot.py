import hashlib
import json
from pathlib import Path
import random
import re
import sys

import torch
from transformers import GenerationConfig

SYSTEM = ("Choose a supplied function when it can fulfill the request. "
          "If none of the supplied functions apply, respond without a tool call.")

@torch.inference_mode()
def run(model,tok,data,out):
    seed=random.Random(42)
    rows=[]
    for category in ("multiple","irrelevance"):
        source=data/f"BFCL_v4_{category}.json"
        examples=[json.loads(line) for line in source.read_text().splitlines()]
        rows.extend((category,x) for x in seed.sample(examples,30))
    answers={x["id"]:x["ground_truth"] for line in (data/"possible_answer/BFCL_v4_multiple.json").read_text().splitlines() if (x:=json.loads(line))}
    names={key:{n for call in value for n in call} for key,value in answers.items()}
    cfg=GenerationConfig(do_sample=False,max_new_tokens=128,use_cache=True,
                         eos_token_id=model.generation_config.eos_token_id,pad_token_id=tok.pad_token_id)
    records=[]
    for category,row in rows:
        tools=[{"type":"function","function":schema} for schema in row["function"]]
        chat=[{"role":"system","content":SYSTEM}]+row["question"][0]
        enc=tok.apply_chat_template(chat,tools=tools,tokenize=True,add_generation_prompt=True,
                                    enable_thinking=False,return_dict=True,return_tensors="pt").to("cuda:0")
        ids=model.generate(**enc,generation_config=cfg)[0,enc.input_ids.shape[1]:]
        raw=tok.decode(ids,skip_special_tokens=False)
        tag="<tool_call>" in raw
        calls=[]
        invalid=False
        for body in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>",raw,re.S):
            try:
                call=json.loads(body)
                if not isinstance(call,dict) or not isinstance(call.get("name"),str):
                    invalid=True
                    continue
                calls.append(call["name"])
            except json.JSONDecodeError:
                invalid=True
        invalid |= tag and not calls
        records.append({"id":row["id"],"category":category,"call_tag":tag,"names":calls,
                        "expected_names":sorted(names.get(row["id"],())),"invalid_call":invalid,"raw":raw})
    (out/"bfcl_v4_baseline.jsonl").write_text("".join(json.dumps(x)+"\n" for x in records))
    summary={"commit":(data/"revision").read_text().strip(),"metric":"call boundary and tool name only","n_per_category":30}
    for kind in ("multiple","irrelevance"):
        subset=[r for r in records if r["category"]==kind]
        summary[kind]={"emitted_call":sum(r["call_tag"] for r in subset),
                       "malformed_call":sum(r["invalid_call"] for r in subset),
                       "correct_tool_name":sum(bool(r["names"]) and set(r["names"])==set(r["expected_names"]) for r in subset)}
    (out/"bfcl_v4_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)
