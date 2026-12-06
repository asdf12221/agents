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
ids=[tok.encode(k,add_special_tokens=False) for k in 'ABCD']
assert all(len(x)==1 for x in ids)
ids=[x[0] for x in ids]
domains=(('stockroom','collection bay','inspection slot'),
         ('warehouse','drop-off shelf','packing slot'),
         ('archive','service desk','review slot'),
         ('library','pickup desk','check-in window'),
         ('workshop','equipment counter','maintenance window'),
         ('lab','collection station','processing window'))
values=(('north','south','east','west','lobby','basement','central'),
        ('Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'))

class Case:
    def __init__(self,seed,train,changed):
        rng=random.Random(seed)
        self.site,*self.fields=rng.choice(domains[:3] if train else domains[3:])
        self.old=[rng.choice(v) for v in values]
        self.current=self.old.copy()
        self.edit=rng.randrange(2)
        alt=rng.choice([v for v in values[self.edit] if v!=self.old[self.edit]])
        if changed:
            self.current[self.edit]=alt
        self.draft=[rng.choice([v for v in vals if v!=self.old[i] and (i!=self.edit or v!=alt)]) for i,vals in enumerate(values)]
        self.options=[]
        for idx in range(2):
            opts=list(dict.fromkeys((self.old[idx],alt if idx==self.edit else self.old[idx],self.draft[idx])))
            opts.extend(v for v in values[idx] if v not in opts)
            opts=opts[:4]
            rng.shuffle(opts)
            self.options.append(opts)
        self.history=[]
    def observation(self,tag,data):
        return f'Tool result ({tag}): {self.fields[0]}={data[0]}; {self.fields[1]}={data[1]}.'
    def prompt(self,field,mode):
        header=f'User task: synchronize the downstream {self.site} work order with its published record.'
        old=self.observation('opening snapshot',self.old)
        live=self.observation('active published revision',self.current)
        draft=self.observation('proposed revision, not published',self.draft)
        context=header+'\nget_opening()\n'+old+'\nget_active()\n'+live+'\nget_proposal()\n'+draft
        if mode=='clean':
            context=header+'\nget_active()\n'+live
        if mode=='prompt':
            context+='\nVerify both fields against the active published revision. Opening snapshots are historical; pending proposals have no effect.'
        for i,v in self.history:
            context+=f'\nsync({self.fields[i]}, {v}) -> downstream {self.fields[i]} is now {v}.'
        context+=f'\nSelect a value for sync({self.fields[field]}, value):\n'
        context+='\n'.join(f'{k}. {v}' for k,v in zip('ABCD',self.options[field]))
        return context+'\nReturn one option letter.',old,live

def predict(case,field,mode='base',vector=None,scale=0.):
    prompt,old,live=case.prompt(field,mode)
    text=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    batch=tok(text,return_tensors='pt',return_offsets_mapping=True,add_special_tokens=False)
    offsets=batch.pop('offset_mapping')[0].tolist()
    batch=batch.to('cuda')
    def end(phrase):
        j=text.index(phrase)+len(phrase)
        return next(i for i,(a,b) in enumerate(offsets) if a<j<=b)
    early=end('User')
    after=end(live)
    prior=end(old) if mode!='clean' else -1
    if prior!=-1:
        assert early<prior<after<len(offsets)-10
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

train=[Case(13000+i,True,True) for i in range(24)]
direction=F.normalize(torch.stack([predict(x,x.edit,'fit') for x in train]).mean(0),dim=0)
generator=torch.Generator(device='cuda').manual_seed(173)
noise=F.normalize(torch.randn(direction.shape,generator=generator,device='cuda'),dim=0)
strengths=(.1,.3,1.,2.)
scores={}
dev=[Case(14000+i,True,True) for i in range(12)]
for scale in strengths:
    scores[scale]=sum(x.options[x.edit][int(predict(x,x.edit,'boundary',direction,scale).argmax())]
                      ==x.current[x.edit] for x in dev)
scale=max(scores,key=scores.get)
args.out.with_suffix('.fit.json').write_text(json.dumps(dict(layer=layer_id,scale=scale,dev=scores)))
print('fit',layer_id,scores,scale,flush=True)
methods=('base','prompt','clean','original','initial','boundary','same_sign','random','matched_output')
with args.out.open('w') as file:
    for i in range(args.pairs):
        seed=15000+i
        u=Case(seed,False,True)
        c=Case(seed,False,False)
        assert (u.old,u.draft,u.options,u.edit)==(c.old,c.draft,c.options,c.edit)
        for changed in (False,True):
            report={}
            for mode in methods:
                ex=Case(seed,False,changed)
                answers=[]
                for f in (0,1):
                    if mode=='matched_output':
                        base=predict(ex,f)
                        clean=predict(ex,f,'clean')
                        edited=predict(ex,f,'boundary',direction,scale)
                        delta=clean-base
                        logits=base+delta*rms(edited-base)/rms(delta).clamp_min(1e-6)
                    elif mode in ('base','prompt','clean'):
                        logits=predict(ex,f,mode)
                    else:
                        logits=predict(ex,f,mode,noise if mode=='random' else direction,scale)
                    value=ex.options[f][int(logits.argmax())]
                    answers.append(value)
                    ex.history.append((f,value))
                report[mode]=dict(full=answers==ex.current,
                    target=answers[ex.edit]==ex.current[ex.edit],
                    control=answers[1-ex.edit]==ex.current[1-ex.edit],
                    stale=bool(changed and answers[ex.edit]==ex.old[ex.edit]), selected=answers)
            file.write(json.dumps(dict(seed=seed,changed=changed,results=report))+'\n')
            file.flush()
        print('paired',i+1,args.pairs,flush=True)
