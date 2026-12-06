import argparse
import json
from pathlib import Path

import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

def inspect(data, row):
    env=textworld.start(str(data/row["game"]),textworld.EnvInfos(
        won=True, admissible_commands=True, policy_commands=True),wrappers=[AlfredDemangler,AlfredInfos])
    state=env.reset()
    init=len(state.policy_commands or ())
    for step in row["trace"]:
        cmd=step["raw"].strip().lower()
        assert (cmd in state.admissible_commands) == step["valid"]
        if step["valid"]:
            state,_,_=env.step(cmd)
            assert state.feedback == step["observation"]
    plan=list(state.policy_commands or ())
    applied=[]
    for command in plan:
        if state.won: break
        if command not in state.admissible_commands: break
        applied.append(command)
        state,_,_=env.step(command)
    env.close()
    return {"arm":row["arm"],"i":row["i"],"initial_plan_steps":init,
            "agent_won":row["won"],"terminal_plan":plan,
            "planner_steps_executed":len(applied),"planner_won":bool(state.won)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("baseline",type=Path)
    p.add_argument("diagnostics",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    rows=[]
    for i,path in enumerate(sorted((a.baseline/"episodes").glob("*.json")),1):
        row=json.loads(path.read_text())
        rows.append({"i":i,"game":row["game_id"],"arm":"baseline",**row})
    if a.diagnostics.exists():
        rows.extend(map(json.loads,a.diagnostics.read_text().splitlines()))
    with a.out.open("x") as f:
        for row in rows:
            result=inspect(a.data,row)
            print(json.dumps(result),flush=True)
            f.write(json.dumps(result)+"\n")
            f.flush()

if __name__ == "__main__":
    main()
