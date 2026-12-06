from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
dataset=Path(sys.argv[2])
records=json.loads((root/'split.json').read_text())
seen_paths={x['game'] for x in records}
for name in ('extension.json','geometry_closed_split.json'):
    seen_paths.update(json.loads((root/name).read_text()))
groups=defaultdict(lambda: defaultdict(list))
for path in dataset.glob('valid_unseen/*/trial_*/game.tw-pddl'):
    meta=path.parent.parent.name.split('-')
    if str(path) in seen_paths or not json.loads(path.read_text()).get('solvable'):
        continue
    groups[meta[-1]][meta[0]].append(path)
selected=[]
for layout, by_family in sorted(groups.items()):
    queues=[]
    for family, paths in sorted(by_family.items()):
        paths.sort(key=lambda path:hashlib.sha256(('raw-confirm-v1/'+str(path.relative_to(dataset))).encode()).hexdigest())
        queues.append(deque(paths))
    layout_cases=[]
    while len(layout_cases)<8 and any(queues):
        for queue in queues:
            if queue and len(layout_cases)<8:
                layout_cases.append(str(queue.popleft()))
    selected.extend(layout_cases)
print({k:sum(map(len,v.values())) for k,v in groups.items()}, len(selected))
assert len(selected)==31 and len(set(selected))==31
assert not set(selected)&seen_paths
(root/'raw_confirmation_split.json').write_text(json.dumps(selected,indent=2))

template=(root/'geometry_closed.py').read_text()
start=template.index('def decisions(')
end=template.index('def run(path,method):')
training='''
import os
shard=int(os.environ['STEERING_CONFIRM_SHARD'])
raw = torch.load(src.parent/'rollouts8.pt',map_location='cuda:0',weights_only=True)['mean']
raw=F.normalize(raw,dim=0)
gen=torch.Generator(device='cuda').manual_seed(2027)
mat=torch.randn((raw.numel(),4),device='cuda',generator=gen)
basis=torch.linalg.qr(mat).Q
bank={'unprojected':raw,'random':F.normalize(raw-basis@(basis.T@raw),dim=0)}

'''
template=template[:start]+training+template[end:]
template=template.replace("'geometry_closed_split.json').read_text())",
                          "'raw_confirmation_split.json').read_text())[shard::4]")
template=template.replace("methods=('base','prompt','unprojected','protected','standard','random')",
                          "methods=('base','prompt','unprojected','random')")
(root/'raw_confirmation.py').write_text(template)
print('Selected',len(selected),'additional task instances')
