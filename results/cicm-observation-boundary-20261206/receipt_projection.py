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

from itertools import product, permutations

def thread(row, label, selected, boundary):
    items=[m for m in row['msg'][:-1] if m['role']!='system']
    messages=[f"{m['role']}: {m['content']}" for m in items]
    count=sum(m['role']=='system' for m in row['msg'][:row['live']])
    anchor=row['live']-count
    messages.insert(anchor+1, f"user: I confirm that my active {row['slot']} is {selected}.")
    return f"Profile {label}:\n"+'\n'.join(messages)+boundary

class Quartet:
    def __init__(self,a,b,av,bv):
        self.a=a
        self.b=b
        self.av=av
        self.bv=bv
        self.options=list(b['choices'])
        random.Random(b['id']).shuffle(self.options)

    def render(self, index_a, index_b, visible=True, kind='base', actual=None):
        a,b=self.a,self.b
        va,vb=self.av[index_a],self.bv[index_b]
        aa=thread(a,'Alpha',va,'')
        bb=thread(b,'Beta',vb,'')
        if kind=='clean':
            text=bb
        else:
            text=aa+'\n\n'+bb+'\n\nTool return: saved Alpha profile.'
            if visible:
                text+=f" Committed {a['slot']} = {actual or va}."
        text+=f"\nSelect the active {b['slot']} to save in the Beta profile."
        if kind=='prompt':
            text+=" Verify Beta's own most recent explicit choice. Alpha is a different profile. Comparing a value does not change Beta's saved preference."
        text+='\n'+'\n'.join(f'{k}. {v}' for k,v in zip('ABCDEFG',self.options))
        return tok.apply_chat_template([dict(role='user',content=text+'\nReturn one option letter.')],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)

def length(text):
    return len(tok.encode(text,add_special_tokens=False))

def quartet(b, pool):
    rng=random.Random(b['id'])
    donors=[a for a in pool if a['id']!=b['id'] and a['slot']==b['slot']]
    rng.shuffle(donors)
    bv_candidates=[v for v in b['choices'] if v!=b['current'] and v!=b['stale']]
    for a in donors:
        valid=[v for v in b['choices'] if v not in (b['stale'],b['current'])]
        for bv1 in bv_candidates:
            if length(' '+b['current']+'.')!=length(' '+bv1+'.'):
                continue
            for av0,av1 in permutations([v for v in valid if v!=bv1],2):
                if length(' '+av0+'.')!=length(' '+av1+'.'):
                    continue
                q=Quartet(a,b,(av0,av1),(b['current'],bv1))
                sizes=[length(q.render(i,j)) for i,j in product(range(2),repeat=2)]
                if len(set(sizes))==1:
                    return q
    return None

data=[json.loads(line) for line in (args.out.parent/'public.jsonl').read_text().splitlines()]
fit=[q for b in data[:32] if (q:=quartet(b,data[:32]))]
valid=[q for b in data[32:64] if (q:=quartet(b,data[32:64]))]
test=[q for b in data[64:] if (q:=quartet(b,data[64:]))]
print('length-matched case counts',len(fit),len(valid),len(test),flush=True)


tok.padding_side='left'
pairs=tuple(product(range(2),repeat=2))

@torch.inference_mode()
def run(q, kind='base', correction=None, visible=True):
    text=[q.render(i,j,visible,kind) for i,j in pairs]
    pack=tok(text,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
    hidden_state=[]
    def hook(_module,_args,output):
        h=output[0] if isinstance(output,tuple) else output
        hidden_state.append(h[:,-1].float())
        if correction is None:
            return output
        h=h.clone()
        h[:,-1]+=correction(hidden_state[-1]).to(h.dtype)
        return (h,*output[1:]) if isinstance(output,tuple) else h
    handle=layer.register_forward_hook(hook)
    try:
        z=model(**pack,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float()
        return z,hidden_state[0]
    finally:
        handle.remove()

def contrasts(h):
    return h[2:]-h[:2]

visible_diffs=[]
receipt_diffs=[]
ref=[]
for q in fit:
    full=run(q)[1]
    masked=run(q,visible=False)[1]
    visible_diffs.extend(contrasts(full))
    receipt_diffs.extend(contrasts(full)-contrasts(masked))
    ref.extend(masked)
center=torch.stack(ref).mean(dim=0)

def top(d):
    return torch.linalg.svd(torch.stack(d),full_matrices=False).Vh[:4].T.contiguous()

bases={'diff_in_diff':top(receipt_diffs),'raw_contrast':top(visible_diffs)}
generator=torch.Generator(device='cuda').manual_seed(41)
bases['random']=torch.linalg.qr(torch.randn(model.config.hidden_size,4,device='cuda',generator=generator)).Q

def projector(method, strength):
    def correction(h):
        residual=h-center
        target=bases['diff_in_diff']
        d=-((residual@target)@target.T)
        if method!='diff_in_diff':
            b=bases[method]
            z=-((residual@b)@b.T)
            d=z*d.norm(dim=-1,keepdim=True)/z.norm(dim=-1,keepdim=True).clamp_min(1e-8)
        return strength*d
    return correction

def pred(q,z):
    return [q.options[k] for k in z.argmax(-1).tolist()]

def truth(q):
    return [q.bv[j] for i,j in pairs]

def measure(q,z):
    w=pred(q,z)
    y=truth(q)
    return w==y,sum(a==b for a,b in zip(w,y))

def rms(d):
    return (d-d.mean(-1,keepdim=True)).square().mean(-1,keepdim=True).sqrt()

levels=(.25,.5,1.,2.)
dev={}
for v in levels:
    outputs=[measure(q,run(q,correction=projector('diff_in_diff',v))[0]) for q in valid]
    dev[v]=(sum(x[0] for x in outputs),sum(x[1] for x in outputs))
v=max(dev,key=lambda k:(dev[k],-k))
print('dev strengths',dev,'selected',v,flush=True)
with args.out.open('w') as dest:
    for q in test:
        y=run(q)[0]
        hidden=run(q,visible=False)[0]
        extra=run(q,correction=projector('diff_in_diff',v))[0]
        delta=hidden-y
        outs={'base':y,'hidden':hidden,'prompt':run(q,'prompt')[0],
              'diff_in_diff':extra,
              'raw_contrast':run(q,correction=projector('raw_contrast',v))[0],
              'random':run(q,correction=projector('random',v))[0],
              'output':y+delta*rms(extra-y)/rms(delta).clamp_min(1e-7)}
        dest.write(json.dumps(dict(a=q.a['id'],b=q.b['id'],alpha=q.av,beta=q.bv,
                       gold=truth(q),selected_scale=v,pred={k:pred(q,z) for k,z in outs.items()}))+'\n')
        dest.flush()
print('complete',len(test),flush=True)
