import json
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import fast_downward
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
from fast_downward import close_lib

src = Path(sys.argv[1])
records = json.loads(src.read_text())
record = next(r for r in records if r['split'] == 'valid_train')
prefix = [item['action'] for item in record['trace'][:-1]]

def environment():
    return textworld.start(record['game'],textworld.EnvInfos(won=True,admissible_commands=True,facts=True),
                           wrappers=[AlfredDemangler,AlfredInfos])

def replicate(env):
    s = env.reset()
    for action in prefix:
        s, _, _ = env.step(action)
    baseline = (frozenset(s.facts), tuple(s.admissible_commands), s.feedback)
    s, _, _ = env.step(record['trace'][-1]['action'])
    return baseline + (frozenset(s.facts), s.feedback, s.won)

start = perf_counter()
a = environment()
reference = replicate(a)
close_lib(a.unwrapped.downward_lib)
print('cold elapsed',round(perf_counter()-start,3),flush=True)
fast_downward.pddl2sas = lru_cache(maxsize=12)(fast_downward.pddl2sas)
start = perf_counter()
b = environment()
for _ in range(7):
    assert replicate(b) == reference
close_lib(b.unwrapped.downward_lib)
print('warm elapsed',round(perf_counter()-start,3),flush=True)
