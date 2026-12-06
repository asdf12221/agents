
from pathlib import Path
import sys

root = Path(sys.argv[1])
original = (root / 'paired_kernel.py').read_text()
prefix = original.split('records=json.loads', 1)[0]
prefix = prefix.replace("if method=='prompt':", "if method=='loop_prompt':")
prefix = prefix.replace('Before choosing, use the current observation to advance the objective, and avoid repeating an action that made no progress.', 'The last action revisited a known state. Try a different action that makes progress on the task.')
prefix = prefix.replace("elif method in ('global','local','neighbor_logits'):", """elif method in ('erase','add','random_erase'):
            v = bank['random'] if method == 'random_erase' else bank['direction']
            ceiling = 0.08 * head.norm()
            if method == 'add':
                amount = torch.minimum(ceiling, bank['amount'])
            else:
                center = bank['random_center'] if method == 'random_erase' else bank['center']
                amount = (head @ v - center).clamp(min=0, max=ceiling)
            h = h.clone()
            h[0,-1] -= (amount * v).to(h.dtype)
        elif method in ('global','local','neighbor_logits'):""")
prefix = prefix.replace("            if method=='neighbor_logits':", """            if method=='repeat_penalty':
                attempted = {a for a, _ in history[-7:]}
                logits = logits - logits.new_tensor([2.0 * (a in attempted) for a in commands])
            if method=='neighbor_logits':""")
prefix = prefix.replace("return (F.normalize(captured[1],dim=0),F.normalize(delta,dim=0),commands[idx].split()[0],commands[alt].split()[0])", "return (captured[1],F.normalize(delta,dim=0),commands[idx].split()[0],commands[alt].split()[0])")
prefix = prefix.replace('won=True,admissible_commands=True','won=True,admissible_commands=True,facts=True')
suffix = '''
def fingerprint(state):
    if state.facts is None:
        raise RuntimeError('Missing simulator facts')
    return frozenset(state.facts)


def fork(env):
    return env.unwrapped.copy()


def branches(env, choices, seen):
    outcomes = {}
    for action in choices:
        copy = fork(env)
        try:
            after, _, _ = copy.step(action)
            outcomes[action] = bool(after.won or fingerprint(after) not in seen)
        finally:
            copy.close()
    return outcomes


def one_step(env, opening, history, state, seen, method):
    action = appraise(opening, history, state.feedback,
                     options(state.admissible_commands, opening, history), method)
    after, _, done = env.step(action)
    history.append((action, after.feedback))
    return bool(after.won or fingerprint(after) not in seen), after, done, action


methods = ('base','loop_prompt','repeat_penalty','add','erase','random_erase')
def walk(path, training, writer=None):
    env = new_env(path)
    try:
        state = env.reset()
        opening = state.feedback
        history = []
        visited = [fingerprint(state)]
        n = 0
        examples = []
        for step in range(30):
            rebounding = len(visited) > 1 and visited[-1] in visited[max(0,len(visited)-6):-1]
            choices = options(state.admissible_commands, opening, history)
            baseline = appraise(opening, history, state.feedback, choices)
            if rebounding and n < 8:
                seen = set(visited)
                outcomes = branches(env, choices, seen)
                if training and not outcomes[baseline] and any(outcomes.values()):
                    good = next(a for a in sorted(choices) if outcomes[a])
                    ex = appraise(opening,history,state.feedback,choices,'fit',good)
                    if ex is not None:
                        examples.append(ex)
                        n += 1
                elif not training and any(outcomes.values()):
                    row = dict(game=path, step=step, baseline=baseline,
                               available=len(choices), novel=sum(outcomes.values()), results={})
                    for method in methods:
                        copy = fork(env)
                        try:
                            past = list(history)
                            new, after, done, action = one_step(copy,opening,past,state,seen,method)
                            rescued = new
                            if not done and not new:
                                rescued, _, _, _ = one_step(copy,opening,past,after,seen,'base')
                            row['results'][method] = [action,new,rescued]
                        finally:
                            copy.close()
                    writer.write(json.dumps(row)+'\\n')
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
'''
(root / 'stagnation_erase.py').write_text(prefix + suffix)

