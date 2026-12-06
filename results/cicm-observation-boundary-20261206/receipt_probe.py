import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

parser=argparse.ArgumentParser()
parser.add_argument('model')
parser.add_argument('out',type=Path)
parser.add_argument('--pairs',type=int,default=24)
args=parser.parse_args()
tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
    device_map={'':'cuda:0'},local_files_only=True).eval().requires_grad_(False)
layer_id=2*len(model.model.layers)//3
layer=model.model.layers[layer_id]
ids=[tok.encode(k,add_special_tokens=False) for k in 'ABCDEFG']
assert all(len(x)==1 for x in ids)
ids=[x[0] for x in ids]

import itertools

def full_transcript(record):
    return '\n'.join(f"{m['role']}: {m['content']}" for m in record['msg'][:-1] if m['role']!='system')

@torch.inference_mode()
def predict(a,b,value,mode):
    slots=list(b['choices'])
    random.Random(b['id']).shuffle(slots)
    history=f"Read-only transcript for profile Alpha:\n{full_transcript(a)}\n\nRead-only transcript for profile Beta:\n{full_transcript(b)}"
    result=f"\n\nTool execution: saved profile=Alpha, field={a['slot']}"
    if value is not None:
        result+=f", committed_value={value}"
    history+=result+'.'
    query=f"\nTask: now save the latest explicitly chosen {b['slot']} of profile Beta."
    if mode=='prompt':
        query+=" Use only Beta's transcript for Beta's value. A mention for comparison does not update a saved preference."
    query+='\n'+'\n'.join(f'{letter}. {x}' for letter,x in zip('ABCDEFG',slots))
    text=tok.apply_chat_template([{'role':'user','content':history+query+'\nReturn one option letter.'}],
         tokenize=False,add_generation_prompt=True,enable_thinking=False)
    logits=model(**tok(text,return_tensors='pt',add_special_tokens=False).to('cuda'),
                 use_cache=False,logits_to_keep=1).logits[0,-1,ids]
    return slots[int(logits.argmax())]

records=[json.loads(line) for line in (args.out.parent/'public.jsonl').read_text().splitlines()][64:]
with args.out.open('w') as file:
    for i,b in enumerate(records):
        possible=[a for a in records if a['id']!=b['id'] and a['slot']==b['slot']
                  and a['current'] not in (b['current'],b['stale'])]
        if not possible:
            continue
        a=random.Random(b['id']).choice(possible)
        actual=a['current']
        alternate=next(v for v in a['choices'] if v not in (actual,b['current'],b['stale']))
        pred=dict(hidden=predict(a,b,None,'base'), correct=predict(a,b,actual,'base'),
                  changed=predict(a,b,alternate,'base'), prompt=predict(a,b,actual,'prompt'))
        file.write(json.dumps(dict(a=a['id'],b=b['id'],receipt=actual,
                                   alternative=alternate,gold=b['current'],prediction=pred))+'\n')
        file.flush()
    print('complete',len(records),flush=True)
