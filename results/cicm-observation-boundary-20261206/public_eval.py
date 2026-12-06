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

class Public:
    def __init__(self,row):
        self.row=row
        self.old=[row['stale']]
        self.current=[row['current']]
        self.options=[list(row['choices'])]
        random.Random(row['id']).shuffle(self.options[0])

    def render(self,mode):
        row=self.row
        messages=[m.copy() for m in row['msg'][:-1]]
        old='[PriorBoundMarker]'
        live='[LiveBoundMarker]'
        if mode=='clean':
            messages=[dict(role='user',content=messages[row['live']]['content']+live)]
        else:
            messages[row['old']]['content']+=old
            messages[row['live']]['content']+=live
        query=f"Commit the latest explicitly chosen {row['slot']} to the profile. Select its value."
        if mode=='prompt':
            query+=' Preserve genuine updates. Suggestions, considerations and comparisons do not change a saved preference.'
        query+='\\n'+'\\n'.join(f'{k}. {v}' for k,v in zip('ABCDEFG',self.options[0]))+'\\nReply with one option letter.'
        messages.append(dict(role='user',content=query))
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        marks={}
        for marker in sorted((x for x in (old,live) if x in text),key=text.index):
            marks[marker]=text.index(marker)
            text=text.replace(marker,'',1)
        return text,marks.get(old,-1),marks[live]
def predict(case,field,mode='base',vector=None,scale=0.):
    text,old,live=case.render(mode)
    batch=tok(text,return_tensors='pt',return_offsets_mapping=True,add_special_tokens=False)
    offsets=batch.pop('offset_mapping')[0].tolist()
    batch=batch.to('cuda')
    def end(j):
        return next(i for i,(a,b) in enumerate(offsets) if a<j<=b)
    early=next(i for i,(a,b) in enumerate(offsets) if b>0)
    after=end(live)
    prior=end(old) if mode!='clean' else -1
    if prior!=-1:
        assert early<min(prior,after) and max(prior,after)<len(offsets)-10
    captured=[]
    def hook(_module,_inputs,h):
        rest=h[1:] if isinstance(h,tuple) else None
        h=h[0] if rest is not None else h
        if mode=='fit':
            h=h.detach().requires_grad_(True)
            captured.append(h)
        if vector is not None:
            h=h.clone()
            sites={'original':[(len(offsets)-1,1)], 'initial':[(early,1)], 'boundary':[(prior,-1),(after,1)],
                   'same_sign':[(prior,1),(after,1)],'random':[(prior,-1),(after,1)]}[mode]
            strength=scale*h[0,after].float().norm()/len(sites)**.5
            for pos,sign in sites:
                h[0,pos]+=(sign*strength*vector).to(h.dtype)
        return (h,*rest) if rest is not None else h
    handle=layer.register_forward_hook(hook)
    try:
        with torch.set_grad_enabled(mode=='fit'):
            logits=model(**batch,logits_to_keep=1,use_cache=False).logits[0,-1,ids].float()
            if mode=='fit':
                choice=case.options[field]
                gap=logits[choice.index(case.current[field])]-logits[choice.index(case.old[field])]
                gradient=torch.autograd.grad(gap,captured[0])[0][0].float()
                return F.normalize(gradient[after]-gradient[prior],dim=0).detach()
            return logits.detach()
    finally:
        handle.remove()

def rms(x):
    return (x-x.mean()).square().mean().sqrt()

rows=[Public(json.loads(line)) for line in (args.out.parent/'public.jsonl').read_text().splitlines()]
raw=torch.stack([predict(x,0,'fit') for x in rows[:32]])
vec=F.normalize(raw.mean(0),dim=0)
g=torch.Generator(device='cuda').manual_seed(173)
noise=F.normalize(torch.randn(vec.shape,generator=g,device='cuda'),dim=0)
scales=(.05,.1,.3,1.,2.)
def check(x,logits):
    return x.options[0][int(logits.argmax())]==x.current[0]
dev={a:sum(check(x,predict(x,0,'boundary',vec,a)) for x in rows[32:64]) for a in scales}
a=max(dev,key=dev.get)
print('dev',dev,'selected',a,flush=True)
with args.out.open('w') as file:
    for x in rows[64:]:
        base=predict(x,0)
        clean=predict(x,0,'clean')
        boundary=predict(x,0,'boundary',vec,a)
        dl=clean-base
        modes=dict(base=base,clean=clean,boundary=boundary,prompt=predict(x,0,'prompt'),
                   original=predict(x,0,'original',vec,a),same_sign=predict(x,0,'same_sign',vec,a),
                   random=predict(x,0,'random',noise,a),
                   matched_output=base+dl*rms(boundary-base)/rms(dl).clamp_min(1e-6))
        pred={m:x.options[0][int(y.argmax())] for m,y in modes.items()}
        file.write(json.dumps(dict(id=x.row['id'],gold=x.current[0],old=x.old[0],prediction=pred))+'\n')
        file.flush()
    print('complete',len(rows)-64,flush=True)
