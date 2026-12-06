from pathlib import Path
import sys
r=Path(sys.argv[1])
src=(r/'protected_geometry.py').read_text()
src=src.replace("    captured=[]",'''    steering_scale=0.08
    if '@' in method:
        method, scale_text = method.split('@')
        steering_scale=float(scale_text)
    captured=[]''')
src=src.replace('(0.08 * head.norm() * bank[method])','(steering_scale * head.norm() * bank[method])')
start=src.index("methods = ('base','unprojected'")
src=src[:start]+'''
def walkthrough(path):
    env=new_env(path)
    try:
        state=env.reset()
        trace=[]
        for action in json.loads(Path(path).read_text())['walkthrough'][:50]:
            if action not in state.admissible_commands:
                return None
            item=dict(obs=state.feedback,commands=list(state.admissible_commands),action=action)
            state, _, done=env.step(action)
            item['after']=state.feedback
            trace.append(item)
            if done:
                break
        return dict(game=path,trace=trace) if state.won else None
    finally:
        env.close()

scales=(0.04,0.08,0.16,0.32)
methods=('base',) + tuple(f'{m}@{a}' for a in scales
                         for m in ('unprojected','protected','standard','random'))
paths=json.loads((src.parent/'extension.json').read_text())
with destination.open('w') as file:
    for path in paths:
        rec=walkthrough(path)
        if rec is None:
            print(Path(path).parent.parent.name,'skipped, walkthrough did not win',flush=True)
            continue
        for step, opening, history, obs, choices, goal in decisions(rec):
            results={m:appraise(opening,history,obs,choices,m) for m in methods}
            row=dict(game=path,step=step,gold=goal,results=results)
            file.write(json.dumps(row)+'\\n')
        file.flush()
        print(Path(path).parent.parent.name,'done',len(rec['trace']),flush=True)
'''
(r/'geometry_sweep.py').write_text(src)
