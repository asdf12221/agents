from pathlib import Path
import sys

r=Path(sys.argv[1])
s=(r/'geometry_sweep.py').read_text().split('def walkthrough(',1)[0]
s += '''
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

unused = json.loads((src.parent/'geometry_closed_split.json').read_text())
methods=('base','prompt','unprojected','protected','standard','random')
with destination.open('w') as writer:
    for path in unused:
        outcome={method:run(path,method) for method in methods}
        writer.write(json.dumps(dict(game=path,results=outcome))+'\\n')
        writer.flush()
        print(Path(path).parent.parent.name,{k:int(v['won']) for k,v in outcome.items()},flush=True)
'''
(r/'geometry_closed.py').write_text(s)

import hashlib
import json
dataset=Path(sys.argv[2])
split=json.loads((r/'split.json').read_text())
extension=json.loads((r/'extension.json').read_text())
used={Path(p).parent.parent.name for p in extension+[x['game'] for x in split]}
families=('pick_and_place_simple','pick_clean_then_place_in_recep','pick_two_obj_and_place')
groups={}
for path in sorted(dataset.glob('valid_unseen/*/trial_*/game.tw-pddl')):
    family, *_, layout=path.parent.parent.name.split('-')
    if path.parent.parent.name not in used and json.loads(path.read_text()).get('solvable'):
        groups.setdefault(layout,{}).setdefault(path.parent.parent.name,path)
selected=[]
for layout, group in sorted(groups.items()):
    by_hash=sorted(group.values(),key=lambda p:hashlib.sha256(('curvature-confirm/'+str(p.relative_to(dataset))).encode()).hexdigest())
    selected.extend(str(p) for p in by_hash[:2])
assert len(selected)>=6
(r/'geometry_closed_split.json').write_text(json.dumps(selected,indent=2))
print('test games:',len(selected),'layouts:',sorted(groups))
