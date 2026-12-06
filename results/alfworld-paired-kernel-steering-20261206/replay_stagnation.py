from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
start = s.index('def fork(')
end = s.index('def one_step(',start)
s = s[:start] + '''def fork(path, history, expected):
    env = new_env(path)
    state = env.reset()
    for action, _ in history:
        state, _, done = env.step(action)
        if done:
            raise RuntimeError('Replay reached a terminal state before branching')
    if fingerprint(state) != expected:
        raise RuntimeError('Fork replay did not reproduce the native state')
    return env


def novel_alternative(path, history, current, choices, seen):
    for action in sorted(choices):
        copy = fork(path, history, current)
        try:
            after, _, _ = copy.step(action)
            if after.won or fingerprint(after) not in seen:
                return action
        finally:
            copy.close()
    return None


''' + s[end:]
s = s.replace("""                outcomes = branches(env, choices, seen)
                if training and not outcomes[baseline] and any(outcomes.values()):
                    good = next(a for a in sorted(choices) if outcomes[a])""", """                current = visited[-1]
                probe = fork(path, history, current)
                try:
                    after, _, _ = probe.step(baseline)
                    native_new = bool(after.won or fingerprint(after) not in seen)
                finally:
                    probe.close()
                good = (baseline if native_new else
                        novel_alternative(path, history, current, choices, seen))
                if training and good is not None and not native_new:""")
s = s.replace("elif not training and any(outcomes.values()):", "elif not training and good is not None:")
s = s.replace('available=len(choices), novel=sum(outcomes.values()), results={})','available=len(choices), results={})')
s = s.replace('copy = fork(env)', 'copy = fork(path, history, current)')
p.write_text(s)
