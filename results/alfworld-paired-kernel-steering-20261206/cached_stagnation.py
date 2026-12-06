import json, sys, hashlib
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import textworld
import fast_downward
from functools import lru_cache
fast_downward.pddl2sas = lru_cache(maxsize=8)(fast_downward.pddl2sas)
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
    if method=='loop_prompt':
        prompt+=" The last action revisited a known state. Try a different action that makes progress on the task."
    inp=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt').to('cuda:0')
    captured=[]
    weights=[]
    def hook(_module,_args,output):
        h=output[0] if isinstance(output,tuple) else output
        head=h[0,-1].float().detach()
        if method=='fit':
            h=h.detach().requires_grad_(True)
            captured.extend([h,head])
        elif method in ('erase','add','random_erase'):
            v = bank['random'] if method == 'random_erase' else bank['direction']
            ceiling = 0.08 * head.norm()
            if method == 'add':
                amount = torch.minimum(ceiling, bank['amount'])
            else:
                center = bank['random_center'] if method == 'random_erase' else bank['center']
                amount = (head @ v - center).clamp(min=0, max=ceiling)
            h = h.clone()
            h[0,-1] -= (amount * v).to(h.dtype)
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
                return (captured[1],F.normalize(delta,dim=0),commands[idx].split()[0],commands[alt].split()[0])
            if method=='repeat_penalty':
                attempted = {a for a, _ in history[-7:]}
                logits = logits - logits.new_tensor([2.0 * (a in attempted) for a in commands])
            if method=='neighbor_logits':
                w=weights[0]
                biases=[sum(w[i]*((v==cmd.split()[0])-(u==cmd.split()[0])) for i,(v,u) in enumerate(bank['verbs'])) for cmd in commands]
                logits=logits+1.0*torch.stack(biases)
            return commands[int(logits.argmax())]
    finally:
        handle.remove()

def new_env(path):
    return textworld.start(str(path),textworld.EnvInfos(won=True,admissible_commands=True,facts=True),wrappers=[AlfredDemangler,AlfredInfos])


def fingerprint(state):
    if state.facts is None:
        raise RuntimeError('Missing simulator facts')
    return frozenset(state.facts)


def fork(env, history, expected):
    state = env.reset()
    for action, _ in history:
        state, _, done = env.step(action)
        if done:
            raise RuntimeError('Replay reached a terminal state before branching')
    if fingerprint(state) != expected:
        raise RuntimeError('Fork replay did not reproduce the native state')
    return env


def novel_alternative(branch_env, history, current, choices, seen):
    for action in sorted(choices):
        copy = fork(branch_env, history, current)
        try:
            after, _, _ = copy.step(action)
            if after.won or fingerprint(after) not in seen:
                return action
        finally:
            copy.close()
    return None


def one_step(env, opening, history, state, seen, method):
    action = appraise(opening, history, state.feedback,
                     options(state.admissible_commands, opening, history), method)
    after, _, done = env.step(action)
    history.append((action, after.feedback))
    return bool(after.won or fingerprint(after) not in seen), after, done, action


methods = ('base','loop_prompt','repeat_penalty','add','erase','random_erase')
def walk(path, training, writer=None):
    env = new_env(path)
    branch_env = new_env(path)
    try:
        state = env.reset()
        opening = state.feedback
        history = []
        visited = [fingerprint(state)]
        n = 0
        examples = []
        known_alternatives = {}
        known_outcomes = {}
        for step in range(30):
            rebounding = len(visited) > 1 and visited[-1] in visited[max(0,len(visited)-6):-1]
            choices = options(state.admissible_commands, opening, history)
            baseline = appraise(opening, history, state.feedback, choices)
            if rebounding and n < 8:
                seen = set(visited)
                current = visited[-1]
                key = (current, baseline)
                if key not in known_outcomes:
                    probe = fork(branch_env, history, current)
                    after, _, _ = probe.step(baseline)
                    known_outcomes[key] = (bool(after.won), fingerprint(after))
                won, resulting_facts = known_outcomes[key]
                native_new = bool(won or resulting_facts not in seen)
                if native_new:
                    good = baseline
                else:
                    context = (current, frozenset(seen))
                    if context not in known_alternatives:
                        known_alternatives[context] = novel_alternative(branch_env, history, current, choices, seen)
                    good = known_alternatives[context]
                if training and good is not None and not native_new:
                    ex = appraise(opening,history,state.feedback,choices,'fit',good)
                    if ex is not None:
                        examples.append(ex)
                        n += 1
                elif not training and good is not None:
                    row = dict(game=path, step=step, baseline=baseline,
                               available=len(choices), results={})
                    for method in methods:
                        copy = fork(branch_env, history, current)
                        try:
                            past = list(history)
                            new, after, done, action = one_step(copy,opening,past,state,seen,method)
                            rescued = new
                            if not done and not new:
                                rescued, _, _, _ = one_step(copy,opening,past,after,seen,'base')
                            row['results'][method] = [action,new,rescued]
                        finally:
                            copy.close()
                    writer.write(json.dumps(row)+'\n')
                    writer.flush()
                    n += 1
            state, _, done = env.step(baseline)
            history.append((baseline, state.feedback))
            visited.append(fingerprint(state))
            if done:
                break
        print(Path(path).parent.parent.name, 'steps',len(history),'eligible',n,'native_won',bool(state.won),flush=True)
        return examples
    finally:
        branch_env.close()
        env.close()



records = json.loads(src.read_text())
training = [r['game'] for r in records if r['split']=='valid_train' and r['won']]
validation = json.loads((src.parent / 'extension.json').read_text())
examples = [e for path in training for e in walk(path,True)]
if not examples:
    raise RuntimeError('No observed stagnation contrast')
heads = torch.stack([e[0] for e in examples])
direction = -F.normalize(torch.stack([e[1] for e in examples]).mean(0),dim=0)
generator = torch.Generator(device='cuda').manual_seed(2027)
random = F.normalize(torch.randn(direction.shape,device='cuda',generator=generator),dim=0)
p = heads @ direction
q = heads @ random
center = p.mean() - p.std(unbiased=False)
random_center = q.mean() - q.std(unbiased=False)
amount = (p - center).clamp(min=0).median()
bank = dict(direction=direction, random=random, center=center, amount=amount,
            random_center=random_center)
print('fit',len(examples),'projection scale',float(amount),flush=True)
torch.save({k:v.cpu() for k,v in bank.items()},destination.with_suffix('.pt'))
with destination.open('w') as writer:
    for path in validation:
        walk(path,False,writer)
