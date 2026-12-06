import sys
from pathlib import Path

root = Path(sys.argv[1])
script = (root / 'stagnation_erase.py').read_text()
start = script.index("records = json.loads(src.read_text())")
script = script[:start] + '''
validation = json.loads((src.parent / 'extension.json').read_text())
bank = torch.load(src.parent / 'stagnation.pt', map_location='cuda:0', weights_only=True)
with destination.open('w') as writer:
    for path in validation:
        walk(path,False,writer)
'''
script = script.replace(
    'import textworld',
    'import textworld\nimport fast_downward\nfrom functools import lru_cache\n'
    'fast_downward.pddl2sas = lru_cache(maxsize=8)(fast_downward.pddl2sas)'
)
script = script.replace('def fork(path, history, expected):\n    env = new_env(path)',
                        'def fork(env, history, expected):')
script = script.replace('def novel_alternative(path, history, current, choices, seen):',
                        'def novel_alternative(branch_env, history, current, choices, seen):')
script = script.replace('fork(path, history, current)', 'fork(branch_env, history, current)')
script = script.replace('    env = new_env(path)\n    try:',
                        '    env = new_env(path)\n    branch_env = new_env(path)\n    try:')
script = script.replace('novel_alternative(path, history, current, choices, seen)',
                        'novel_alternative(branch_env, history, current, choices, seen)')
script = script.replace('    finally:\n        env.close()\n',
                        '    finally:\n        branch_env.close()\n        env.close()\n')
(root / 'fast_stagnation_validation.py').write_text(script)
