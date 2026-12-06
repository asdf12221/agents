import sys
from pathlib import Path

root = Path(sys.argv[1])
original = (root / 'stagnation_erase.py').read_text()
prefix = (root / 'fast_stagnation_validation.py').read_text().split('validation = json.loads', 1)[0]
suffix = original[original.index('records = json.loads(src.read_text())'):]
prefix = prefix.replace('        examples = []', '        examples = []\n        known_alternatives = {}\n        known_outcomes = {}')
start = prefix.index('                probe = fork')
end = prefix.index('                if training and good',start)
prefix = prefix[:start] + '''                key = (current, baseline)
                if key not in known_outcomes:
                    probe = fork(branch_env, history, current)
                    after, _, _ = probe.step(baseline)
                    known_outcomes[key] = (bool(after.won), fingerprint(after))
                won, resulting_facts = known_outcomes[key]
                native_new = bool(won or resulting_facts not in seen)
                if native_new:
                    good = baseline
                else:
                    context = (current, frozenset(seen))
                    if context not in known_alternatives:
                        known_alternatives[context] = novel_alternative(branch_env, history, current, choices, seen)
                    good = known_alternatives[context]
''' + prefix[end:]
assert prefix.endswith('\n')
(root / 'cached_stagnation.py').write_text(prefix + suffix)
