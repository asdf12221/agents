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
    captured=[]
    weights=[]
    def hook(_module,_args,output):
        h=output[0] if isinstance(output,tuple) else output
        head=h[0,-1].float().detach()
        if method=='fit':
            h=h.detach().requires_grad_(True)
            captured.extend([h,head])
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
        with torch.set_grad_enabled(method=='fit'):
            logits=model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1,codes[:len(commands)]].float()
            if method=='fit':
                idx=commands.index(goal)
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

records=json.loads(src.read_text())
fit=[]
training_games=[]
for rec in records:
    if rec['split']!='valid_train' or not rec['won']: continue
    training_games.append(rec['game'])
    opening=rec['trace'][0]['obs']
    history=[]
    for item in rec['trace']:
        obs=item['obs']
        cmds=options(item['commands'],opening,history)
        vec=appraise(opening,history,obs,cmds,'fit',item['action'])
        if vec is not None: fit.append(vec)
        history.append((item['action'],item['after']))
if not fit:
    raise RuntimeError('No supported disagreement with successful training walkthroughs')
bank={'anchors':torch.stack([v[0] for v in fit]),'vectors':torch.stack([v[1] for v in fit]),'verbs':[(v[2],v[3]) for v in fit]}
bank['mean']=bank['vectors'].mean(0)
torch.save({k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in bank.items()},destination.with_suffix('.pt'))
print('fit contrasts',len(fit),'games',len(training_games),flush=True)

def run(path,method):
    env=new_env(path)
    try:
        s=env.reset()
        opening=s.feedback
        history=[]
        for _ in range(30):
            if s.won: break
            choices=options(s.admissible_commands,opening,history)
            action=appraise(opening,history,s.feedback,choices,method)
            s,r,done=env.step(action)
            history.append((action,s.feedback))
            if done: break
        return dict(won=bool(s.won),actions=[h[0] for h in history],steps=len(history))
    finally:
        env.close()

held=[r['game'] for r in records if r['split']=='valid_unseen' and r['won']]
assert held
with destination.open('w') as f:
    for name in held:
        results={method:run(name,method) for method in method_names}
        f.write(json.dumps(dict(game=name,results=results))+'\n')
        f.flush()
        print(Path(name).parent.parent.name,{m: int(x['won']) for m,x in results.items()},flush=True)
