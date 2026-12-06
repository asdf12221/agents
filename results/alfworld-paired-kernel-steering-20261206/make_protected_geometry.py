import sys
from pathlib import Path

root = Path(sys.argv[1])
template = (root / 'paired_kernel.py').read_text().split('records=json.loads', 1)[0]
template = template.replace("if method=='fit':", "if method in ('fit','geometry'):")
template = template.replace("method=='fit'):", "method in ('fit','geometry')):")
template = template.replace(
    "        elif method in ('global','local','neighbor_logits'):",
    """        elif method in ('unprojected','protected','standard','random'):
            h = h.clone()
            h[0,-1] += (0.08 * head.norm() * bank[method]).to(h.dtype)
        elif method in ('global','local','neighbor_logits'):""")
template = template.replace("                if int(logits.argmax())==idx: return None", """                if method=='geometry':
                    keep = torch.arange(len(commands),device=logits.device)!=idx
                    margin = logits[idx]-logits[keep].logsumexp(0)
                    gradient = torch.autograd.grad(margin,captured[0])[0][0,-1].float()
                    prob = margin.detach().sigmoid()
                    return int(logits.argmax())==idx, gradient * (prob*(1-prob)).sqrt()
                if int(logits.argmax())==idx: return None""")
suffix = '''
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

methods = ('base','unprojected','protected','standard','random')
with destination.open('w') as file:
    for rec in records:
        if rec['split'] != 'valid_unseen' or not rec['won']:
            continue
        for step, opening, history, obs, choices, goal in decisions(rec):
            results={m:appraise(opening,history,obs,choices,m) for m in methods}
            row=dict(game=rec['game'],step=step,gold=goal,results=results)
            file.write(json.dumps(row)+'\\n')
            file.flush()
        print(Path(rec['game']).parent.parent.name,'done',flush=True)
'''
(root / 'protected_geometry.py').write_text(template + suffix)
