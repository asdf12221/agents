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
dimension=model.config.hidden_size

def forward(prompts, direction=None):
    pack=tok(prompts,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
    hook=None
    if direction is not None:
        def change(_module,_args,output):
            hidden=output[0] if isinstance(output,tuple) else output
            detach=hidden.detach()
            norm=detach[:,-1].float().norm(dim=-1,keepdim=True)
            final=detach[:,-1]+(norm*direction).to(hidden.dtype)
            fixed=torch.cat((detach[:,:-1], final[:,None]),dim=1)
            return (fixed,*output[1:]) if isinstance(output,tuple) else fixed
        hook=layer.register_forward_hook(change)
    try:
        return model(**pack,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float()
    finally:
        if hook is not None:
            hook.remove()

def predict(q, kind='base', direction=None, visible=True):
    return forward([q.render(i,j,visible,kind) for i,j in pairs],direction)

def answers(q,logits):
    return [q.options[k] for k in logits.argmax(-1).tolist()]

def truth(q):
    return [q.bv[j] for i,j in pairs]

def ce(q,logits):
    correct=torch.tensor([q.options.index(v) for v in truth(q)],device='cuda')
    return F.cross_entropy(logits,correct)

def js(logits):
    logp,logq=logits.reshape(2,2,-1).log_softmax(-1).unbind(0)
    logm=torch.logaddexp(logp,logq)-0.6931471805599453
    return 0.5*((logp.exp()*(logp-logm)).sum(-1)+(logq.exp()*(logq-logm)).sum(-1)).mean()

def fit_vectors():
    grad_target=[]
    grad_noise=[]
    for case in fit:
        with torch.no_grad():
            base=predict(case)
        weights=base.detach().requires_grad_(True)
        w_task=torch.autograd.grad(ce(case,weights),weights)[0]
        w_nuisance=torch.autograd.grad(js(weights),weights)[0]
        g=torch.zeros(dimension,device='cuda')
        h=torch.zeros_like(g)
        for idx,(i,j) in enumerate(pairs):
            v=torch.zeros(dimension,device='cuda',requires_grad=True)
            z=forward([case.render(i,j)],direction=v)[0]
            g+=torch.autograd.grad(z,v,w_task[idx],retain_graph=True)[0].detach()
            h+=torch.autograd.grad(z,v,w_nuisance[idx])[0].detach()
        grad_target.append(g)
        grad_noise.append(h)
    objective=torch.stack(grad_target).mean(0)
    nuisance=torch.stack(grad_noise).mean(0)
    return (F.normalize(-objective,dim=0),F.normalize(-(objective+nuisance),dim=0),
            float(nuisance.norm()/objective.norm().clamp_min(1e-12)))

def scores(q,logits):
    predicted=answers(q,logits)
    gold=truth(q)
    accuracy=sum(p==g for p,g in zip(predicted,gold))
    true_update=sum(predicted[i]==gold[i] and predicted[i+1]==gold[i+1] for i in (0,2))
    return accuracy, true_update, all(p==g for p,g in zip(predicted,gold))

def centered(x):
    return x-x.mean(-1,keepdim=True)

def rms(x):
    return centered(x).square().mean(-1,keepdim=True).sqrt()

assert min(len(fit),len(valid),len(test))>=12
target, both, ratio=fit_vectors()
generator=torch.Generator(device='cuda').manual_seed(7291)
random_dir=F.normalize(torch.randn(dimension,generator=generator,device='cuda'),dim=0)
print('fitted two vectors',ratio,float(target@both),flush=True)
strengths=(0.,.03,.08,.16,.32)
with torch.no_grad():
    trials={a:[scores(q,predict(q,direction=target*a)) for q in valid] for a in strengths}
    scale=max(trials,key=lambda a:(sum(x[2] for x in trials[a]),sum(x[0] for x in trials[a]),-a))
    print('development', {a:[sum(x[2] for x in t),sum(x[0] for x in t)] for a,t in trials.items()},
          'chosen',scale,flush=True)
    with args.out.open('w') as dest:
        for q in test:
            y=predict(q)
            y2=predict(q,direction=both*scale)
            clean=predict(q,kind='clean')
            noc=predict(q,visible=False)
            delta=noc-y
            outputs={
                'base':y,'hidden':noc,'clean':clean,'prompt':predict(q,'prompt'),
                'target':predict(q,direction=target*scale),'preserve':y2,
                'random':predict(q,direction=random_dir*scale),
                'output':y+delta*rms(y2-y)/rms(delta).clamp_min(1e-7),
            }
            dest.write(json.dumps(dict(a=q.a['id'],b=q.b['id'],alpha=q.av,beta=q.bv,
                           gold=truth(q),selected_scale=scale,
                           pred={k:answers(q,z) for k,z in outputs.items()}))+'\n')
            dest.flush()
    print('complete',len(test),flush=True)
