from pathlib import Path
import json,sys,hashlib
from collections import Counter

p=Path(sys.argv[1])
rows=json.loads(p.read_text())
data=Path(sys.argv[2])
test=[Path(r['game']) for r in rows if r['split']=='valid_unseen']
floorplans={path.parent.parent.name.rsplit('-',1)[-1] for path in test}
families={'pick_and_place_simple','pick_clean_then_place_in_recep','pick_two_obj_and_place'}
eligible=[]
for path in data.glob('*/trial_*/game.tw-pddl'):
    kind,*_,floor=path.parent.parent.name.split('-')
    if kind not in families or floor not in floorplans or path in test:
        continue
    eligible.append(path)
eligible.sort(key=lambda p:hashlib.sha256(str(p.relative_to(data)).encode()).hexdigest())
chosen=[]
c=Counter()
for path in eligible:
    kind,*_,floor=path.parent.parent.name.split('-')
    key=(kind,floor)
    if c[key] or not json.loads(path.read_text()).get('solvable',False): continue
    c[key]+=1
    chosen.append(str(path))
Path(sys.argv[3]).write_text(json.dumps(chosen,indent=2)+'\n')
print(len(chosen),dict(Counter(Path(n).parent.parent.name.rsplit('-',1)[1] for n in chosen)))
