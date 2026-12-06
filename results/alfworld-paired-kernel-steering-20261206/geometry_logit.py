import json, sys, hashlib
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

src, model_path, destination = map(Path,sys.argv[1:4])
method_names=('base','prompt','global','neighbor_logits','local')
tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
model.requires_grad_(False)
layer=model.model.layers[20]
from string import ascii_letters, digits
labels=[c for c in ascii_letters+digits+'αβγδεζηθικλμνξοπρστυφχψω' if len(tokenizer.encode(c,add_special_tokens=False))==1]
codes=[tokenizer.encode(x,add_special_tokens=False) for x in labels]
assert all(len(c)==1 for c in codes)
codes=[x[0] for x in codes]
assert len(codes)==len(set(codes))
bank=None

def options(commands,opening,history):
    cmds=sorted(set(commands))
    signature=hashlib.sha256(repr((opening, history, cmds)).encode()).hexdigest()
    Random(signature).shuffle(cmds)
    if not cmds or len(cmds)>len(labels):
        raise ValueError(f'Unsupported command count {len(cmds)}')
    return cmds

def appraise(opening,history,obs,commands,method='base',goal=None,return_scores=False):
    menu='\n'.join(f'{label}. {command}' for label,command in zip(labels,commands))
    past='\n'.join(f'{cmd}: {x}' for cmd,x in history[-7:])
    prompt=f'{opening}\n\nRecent action results:\n{past}\n\nCurrent observation:\n{obs}\n\nAvailable actions:\n{menu}\nChoose one action. Output only its label.'
    if method=='prompt':
        prompt+=" Before choosing, use the current observation to advance the objective, and avoid repeating an action that made no progress."
    inp=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt').to('cuda:0')
    steering_scale=0.08
    if '@' in method:
        method, scale_text = method.split('@')
        steering_scale=float(scale_text)
    captured=[]
    weights=[]
    def hook(_module,_args,output):
        h=output[0] if isinstance(output,tuple) else output
        head=h[0,-1].float().detach()
        if method in ('fit','geometry'):
            h=h.detach().requires_grad_(True)
            captured.extend([h,head])
        elif method in ('unprojected','protected','standard','random'):
            h = h.clone()
            h[0,-1] += (steering_scale * head.norm() * bank[method]).to(h.dtype)
        elif method in ('global','local','neighbor_logits'):
            z=F.normalize(head,dim=0)
            w=torch.softmax((bank['anchors']@z)/0.10,dim=0)
            weights.append(w)
            if method!='neighbor_logits':
                d=bank['mean'] if method=='global' else w@bank['vectors']
                if d.norm()>1e-8:
                    h=h.clone()
                    h[0,-1]+=(0.08*head.norm()*F.normalize(d,dim=0)).to(h.dtype)
        return (h,*output[1:]) if isinstance(output,tuple) else h
    handle=layer.register_forward_hook(hook)
    try:
        with torch.set_grad_enabled(method in ('fit','geometry')):
            logits=model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1,codes[:len(commands)]].float()
            if method in ('fit','geometry'):
                idx=commands.index(goal)
                if method=='geometry':
                    keep = torch.arange(len(commands),device=logits.device)!=idx
                    margin = logits[idx]-logits[keep].logsumexp(0)
                    gradient = torch.autograd.grad(margin,captured[0])[0][0,-1].float()
                    prob = margin.detach().sigmoid()
                    return int(logits.argmax())==idx, gradient * (prob*(1-prob)).sqrt()
                if int(logits.argmax())==idx: return None
                alt=int(logits.argmax())
                delta=torch.autograd.grad(logits[idx]-logits[alt],captured[0])[0][0,-1].float()
                return (F.normalize(captured[1],dim=0),F.normalize(delta,dim=0),commands[idx].split()[0],commands[alt].split()[0])
            if method=='neighbor_logits':
                w=weights[0]
                biases=[sum(w[i]*((v==cmd.split()[0])-(u==cmd.split()[0])) for i,(v,u) in enumerate(bank['verbs'])) for cmd in commands]
                logits=logits+1.0*torch.stack(biases)
            if return_scores:
                return logits.detach()
            return commands[int(logits.argmax())]
    finally:
        handle.remove()

def new_env(path):
    return textworld.start(str(path),textworld.EnvInfos(won=True,admissible_commands=True),wrappers=[AlfredDemangler,AlfredInfos])


def decisions(rec):
    opening=rec['trace'][0]['obs']
    history=[]
    for step,item in enumerate(rec['trace']):
        choices=options(item['commands'],opening,history)
        yield step, opening, list(history), item['obs'], choices, item['action']
        history.append((item['action'],item['after']))


records = json.loads(src.read_text())
vectors = {False: [], True: []}
for rec in records:
    if rec['split'] != 'valid_train' or not rec['won']:
        continue
    for step, opening, history, obs, choices, gold in decisions(rec):
        if len(choices) < 2:
            continue
        correct, vector = appraise(opening,history,obs,choices,'geometry',gold)
        if len(vectors[correct]) < 32:
            vectors[correct].append(vector)
    if min(map(len,vectors.values())) >= 32:
        break

count = min(map(len,vectors.values()))
if count < 8:
    raise RuntimeError(f'Only {count} paired geometry examples per condition')
raw = torch.load(src.parent / 'rollouts8.pt', map_location='cuda:0',weights_only=True)['mean']
raw = F.normalize(raw,dim=0)
generator = torch.Generator(device='cuda').manual_seed(2027)
random = torch.randn((raw.shape[0],4),generator=generator,device='cuda')
random_basis = torch.linalg.qr(random).Q.T

def basis(rows):
    _, singular, directions = torch.linalg.svd(torch.stack(rows[:count]), full_matrices=False)
    return directions[:4], singular.tolist()

def project(raw, directions):
    return F.normalize(raw - directions.T@(directions@raw), dim=0)

protected_basis, healthy_spectrum = basis(vectors[True])
standard_basis, failure_spectrum = basis(vectors[False])
bank = {'unprojected':raw, 'protected':project(raw, protected_basis),
        'standard':project(raw, standard_basis), 'random':project(raw, random_basis)}
print('fit counts',count,'per condition', 'projection cosine',
      {k:float(v @ raw) for k,v in bank.items()},flush=True)
metadata=dict(fit_per_condition=count,projections={k:float(v @ raw) for k,v in bank.items()},
              healthy_singular_values=healthy_spectrum,incorrect_singular_values=failure_spectrum)
destination.with_suffix('.meta.json').write_text(json.dumps(metadata,indent=2))


def walkthrough(path):
    env=new_env(path)
    try:
        state=env.reset()
        trace=[]
        for action in json.loads(Path(path).read_text())['walkthrough'][:50]:
            if action not in state.admissible_commands:
                return None
            item=dict(obs=state.feedback,commands=list(state.admissible_commands),action=action)
            state, _, done=env.step(action)
            item['after']=state.feedback
            trace.append(item)
            if done:
                break
        return dict(game=path,trace=trace) if state.won else None
    finally:
        env.close()


def rms(logits, original):
    delta=logits-original
    return float((delta-delta.mean()).square().mean().sqrt())

paths=json.loads((src.parent/'extension.json').read_text())
with destination.open('w') as file:
    for path in paths:
        rec=walkthrough(path)
        if rec is None:
            continue
        for step, opening, history, obs, choices, gold in decisions(rec):
            def scores(method):
                return appraise(opening,history,obs,choices,method,return_scores=True)

            base=scores('base')
            protected=scores('protected@0.08')
            target=rms(protected,base)
            lo, hi=0.0,0.32
            raw=scores('unprojected@0.08')
            matches=[(abs(rms(raw,base)-target),0.08,raw)]
            for _ in range(8):
                a=(lo+hi)/2
                trial=scores(f'unprojected@{a}')
                shift=rms(trial,base)
                matches.append((abs(shift-target),a,trial))
                if shift>target:
                    hi=a
                else:
                    lo=a
            _, alpha, matched=min(matches,key=lambda item:item[0])
            answers={'base':base,'protected':protected,'unprojected':raw,'rms_matched_raw':matched}
            outcomes={method:choices[int(pred.argmax())] for method,pred in answers.items()}
            file.write(json.dumps(dict(game=path,step=step,gold=gold,results=outcomes,
                                       matched_alpha=alpha,protected_rms=target,
                                       matched_rms=rms(matched,base)))+'\n')
        file.flush()
        print(Path(path).parent.parent.name,'done',flush=True)
