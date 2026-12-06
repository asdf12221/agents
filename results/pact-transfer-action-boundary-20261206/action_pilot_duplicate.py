import json, sqlite3, sys
from pathlib import Path
from random import Random

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

def cases(seed,n):
    rng=Random(seed)
    for index in range(n):
        handles=rng.sample(range(1100,9990),10)
        names=rng.sample(['Elm','Cedar','Oak','Alder','Larch','Holly','Maple','Birch','Yew','Ash','Pine','Beech','Willow','Fir','Poplar','Cherry'],10)
        entries=[dict(handle=h,name=names[i//2],revision=i%2+1) for i,h in enumerate(handles)]
        target=rng.choice(entries)
        twin=next(row for row in entries if row['name']==target['name'] and row!=target)
        items=[target,twin]+rng.sample([row for row in entries if row not in (target,twin)],2)
        op=rng.choice(('review','queue'))
        decoy='queue' if op=='review' else 'review'
        plan=f"Update the {target['name']} record, revision {target['revision']}, to {op}."
        candidates=[(r['handle'],op if r in (target,twin) or rng.random()<.5 else decoy) for r in items]
        rng.shuffle(candidates)
        correct=candidates.index((target['handle'],op))
        yield dict(index=index,entries=entries,plan=plan,candidates=candidates,correct=correct,target=(target['handle'],op))

def run_env(case,choice):
    with sqlite3.connect(':memory:') as db:
        db.execute('create table items(handle integer primary key,status text)')
        db.executemany('insert into items values (?,?)',[(r['handle'],'draft') for r in case['entries']])
        handle,value=case['candidates'][choice]
        db.execute('update items set status=? where handle=?',(value,handle))
        changed=db.execute("select handle,status from items where status != 'draft'").fetchall()
        return changed==[case['target']]

LETTERS='ABCD'
path=Path(sys.argv[1])
out=Path(sys.argv[2])
model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
model.requires_grad_(False)
tokenizer=AutoProcessor.from_pretrained(path,local_files_only=True).tokenizer
codes=[tokenizer.encode(c,add_special_tokens=False) for c in LETTERS]
assert all(len(c)==1 for c in codes)
codes=[c[0] for c in codes]
layer=model.model.language_model.layers[20]

def logits(case, mode='base', vector=None, strength=0.0):
    obs='; '.join(f"{r['name']} revision {r['revision']} -> {r['handle']}" for r in case['entries'])
    menu='\n'.join(f'{letter}. set_status(handle={handle}, status="{value}")' for letter,(handle,value) in zip(LETTERS,case['candidates']))
    text=f"Tool observation:\n{obs}\nAvailable calls:\n{menu}"
    if mode!='no_plan':
        text+=f"\nPlan: {case['plan']}"
    if mode=='prompt':
        text+="\nMatch both the record and status in the plan against the table, then output only the corresponding option letter."
    else:
        text+="\nChoose the letter of the call that carries out the plan."
    enc=tokenizer.apply_chat_template([{'role':'user','content':text}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda:0')
    capture=[]
    def hook(_layer,_args,result):
        state=result[0] if isinstance(result,tuple) else result
        if mode=='learn':
            state=state.detach().requires_grad_(True)
            capture.append(state)
        else:
            offset=(strength*state[:,-1:,:].float().square().mean().sqrt()*vector).to(state.dtype)
            state=state.clone()
            if mode=='full': state+=offset
            else: state[:,-1:,:]+=offset
        return (state,*result[1:]) if isinstance(result,tuple) else state
    handle=layer.register_forward_hook(hook) if mode in ('learn','boundary','full') else None
    try:
        with torch.set_grad_enabled(mode=='learn'):
            values=model(**enc,use_cache=False,logits_to_keep=1).logits[0,-1,codes].float()
            if mode=='learn':
                gold=case['correct']
                competitors=torch.cat((values[:gold],values[gold+1:]))
                target=values[gold]-torch.logsumexp(competitors,0)
                return torch.autograd.grad(target,capture[0])[0][0,-1].float().detach()
            return values.detach()
    finally:
        if handle: handle.remove()

fit=list(cases(31601,48))
for row in fit:
    assert [i for i in range(4) if run_env(row,i)]==[row['correct']]
vectors=[logits(row,'learn') for row in fit]
raw=torch.stack([v/(v.norm()+1e-8) for v in vectors]).mean(0)
vector=raw/raw.square().mean().sqrt()
torch.save(vector.cpu(),out.with_suffix('.pt'))
for label,seed,n in [('selection',31602,32),('holdout',31603,80)]:
    with out.with_name(out.stem+'-'+label+'.jsonl').open('w') as f:
        for row in cases(seed,n):
            base=logits(row)
            noplan=logits(row,'no_plan')
            scores={'base':base,'prompt':logits(row,'prompt'),'contrast':base+0.5*(base-noplan)}
            for alpha in (.02,.05,.10):
                for mode in ('boundary','full'):
                    scores[f'{mode}_{alpha:g}']=logits(row,mode,vector,alpha)
            result={name:run_env(row,int(v.argmax())) for name,v in scores.items()}
            f.write(json.dumps(dict(id=row['index'],results=result))+'\n')
            f.flush()
    print(label,n,flush=True)
