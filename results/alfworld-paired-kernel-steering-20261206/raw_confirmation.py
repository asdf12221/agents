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

def appraise(opening,history,obs,commands,method='base',goal=None):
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
            return commands[int(logits.argmax())]
    finally:
        handle.remove()

def new_env(path):
    return textworld.start(str(path),textworld.EnvInfos(won=True,admissible_commands=True),wrappers=[AlfredDemangler,AlfredInfos])



import os
shard=int(os.environ['STEERING_CONFIRM_SHARD'])
raw = torch.load(src.parent/'rollouts8.pt',map_location='cuda:0',weights_only=True)['mean']
raw=F.normalize(raw,dim=0)
gen=torch.Generator(device='cuda').manual_seed(2027)
mat=torch.randn((raw.numel(),4),device='cuda',generator=gen)
basis=torch.linalg.qr(mat).Q
bank={'unprojected':raw,'random':F.normalize(raw-basis@(basis.T@raw),dim=0)}

def run(path,method):
    env=new_env(path)
    try:
        state=env.reset()
        opening=state.feedback
        history=[]
        for _ in range(30):
            if state.won:
                break
            commands=options(state.admissible_commands,opening,history)
            action=appraise(opening,history,state.feedback,commands,method)
            state,_,done=env.step(action)
            history.append((action,state.feedback))
            if done:
                break
        return dict(won=bool(state.won),actions=[a for a,_ in history],steps=len(history))
    finally:
        env.close()

unused = json.loads((src.parent/'raw_confirmation_split.json').read_text())[shard::4]
methods=('base','prompt','unprojected','random')
with destination.open('w') as writer:
    for path in unused:
        outcome={method:run(path,method) for method in methods}
        writer.write(json.dumps(dict(game=path,results=outcome))+'\n')
        writer.flush()
        print(Path(path).parent.parent.name,{k:int(v['won']) for k,v in outcome.items()},flush=True)
