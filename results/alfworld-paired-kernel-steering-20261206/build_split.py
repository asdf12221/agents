from pathlib import Path
import sys,json,time
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

root=Path(sys.argv[1])
destination=Path(sys.argv[2])
records=[]
seen=set()
for leaf in ('valid_unseen','valid_train'):
    import hashlib
    eligible=('pick_and_place_simple','pick_clean_then_place_in_recep','pick_two_obj_and_place')
    files=[p for p in (root/leaf).glob('*/trial_*/game.tw-pddl') if p.parent.parent.name.split('-')[0] in eligible]
    files=sorted(files,key=lambda f:hashlib.sha256(str(f.relative_to(root)).encode()).hexdigest())
    picks=[]
    counts={}
    for f in files:
        group=f.parent.parent.name.split('-')
        if len(group)!=5 or group[-1] in seen or counts.get(group[0],0)>=4: continue
        if not json.loads(f.read_text()).get('solvable'): continue
        seen.add(group[-1])
        counts[group[0]]=counts.get(group[0],0)+1
        picks.append(f)
        if len(picks)==12: break
    for path in picks:
        start=time.monotonic()
        env=textworld.start(str(path),textworld.EnvInfos(won=True,admissible_commands=True),wrappers=[AlfredDemangler,AlfredInfos])
        try:
            s=env.reset()
            trace=[]
            for action in json.loads(path.read_text())['walkthrough'][:50]:
                if s.won: break
                if action not in s.admissible_commands: break
                obs=s.feedback
                commands=s.admissible_commands
                s,_,done=env.step(action)
                trace.append(dict(obs=obs,commands=commands,action=action,after=s.feedback))
                if done: break
            row=dict(game=str(path),split=leaf,trace=trace,won=bool(s.won),elapsed=round(time.monotonic()-start,2))
            records.append(row)
            print(leaf,path.parent.parent.name,len(trace),s.won,row['elapsed'],flush=True)
        finally: env.close()
        destination.write_text(json.dumps(records,indent=2))
