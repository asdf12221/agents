import argparse
import json
from pathlib import Path

import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

def inspect(data, row):
    env=textworld.start(str(data/row["game"]),textworld.EnvInfos(
        won=True, admissible_commands=True, facts=True),wrappers=[AlfredDemangler,AlfredInfos])
    state=env.reset()
    raw_env = env.unwrapped
    def plan_now():
        return list(raw_env._pddl_state.replan(raw_env._entity_infos) or ())
    init=len(plan_now())
    seen=set()
    for step in row["trace"]:
        cmd=step["raw"].strip().lower()
        assert (cmd in state.admissible_commands) == step["valid"]
        if step["valid"]:
            seen.add((tuple(sorted(map(str, state.facts or ()))), cmd))
            state,_,_=env.step(cmd)
            assert state.feedback == step["observation"]
    plan=plan_now()
    applied=[]
    would_be_masked=[]
    for command in plan:
        if state.won: break
        if command not in state.admissible_commands: break
        key=tuple(sorted(map(str, state.facts or ())))
        if (key, command) in seen and any((key, x) not in seen for x in state.admissible_commands):
            would_be_masked.append(len(applied))
        applied.append(command)
        seen.add((key,command))
        state,_,_=env.step(command)
    env.close()
    return {"arm":row["arm"],"i":row["i"],"initial_plan_steps":init,
            "agent_won":row["won"],"terminal_plan":plan,
            "would_be_masked":would_be_masked,"planner_steps_executed":len(applied),"planner_won":bool(state.won)}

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
