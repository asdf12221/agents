from pathlib import Path
import sys,json,time
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

root=Path(sys.argv[1])
records=[]
for leaf in ('valid_train','valid_unseen'):
    files=list((root/leaf).glob('pick_and_place_simple-*/trial_*/game.tw-pddl'))
    if not files:
        files=list((root/leaf).glob('*/trial_*/game.tw-pddl'))
    files=sorted(files,key=lambda p:p.stat().st_size)
    for path in files[:3]:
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
        Path(sys.argv[2]).write_text(json.dumps(records,indent=2))
