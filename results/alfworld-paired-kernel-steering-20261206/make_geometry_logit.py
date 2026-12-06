from pathlib import Path
import sys

path=Path(sys.argv[1])
src=(path/'geometry_sweep.py').read_text()
src=src[:src.index('scales=(0.04')]
src=src.replace("method='base',goal=None):","method='base',goal=None,return_scores=False):")
src=src.replace("            return commands[int(logits.argmax())]","            if return_scores:\n                return logits.detach()\n            return commands[int(logits.argmax())]")
src += '''
def rms(logits, original):
    delta=logits-original
    return float((delta-delta.mean()).square().mean().sqrt())

paths=json.loads((src.parent/'extension.json').read_text())
with destination.open('w') as file:
    for path in paths:
        rec=walkthrough(path)
        if rec is None:
            continue
        for step, opening, history, obs, choices, gold in decisions(rec):
            def scores(method):
                return appraise(opening,history,obs,choices,method,return_scores=True)

            base=scores('base')
            protected=scores('protected@0.08')
            target=rms(protected,base)
            lo, hi=0.0,0.32
            raw=scores('unprojected@0.08')
            matches=[(abs(rms(raw,base)-target),0.08,raw)]
            for _ in range(8):
                a=(lo+hi)/2
                trial=scores(f'unprojected@{a}')
                shift=rms(trial,base)
                matches.append((abs(shift-target),a,trial))
                if shift>target:
                    hi=a
                else:
                    lo=a
            _, alpha, matched=min(matches,key=lambda item:item[0])
            answers={'base':base,'protected':protected,'unprojected':raw,'rms_matched_raw':matched}
            outcomes={method:choices[int(pred.argmax())] for method,pred in answers.items()}
            file.write(json.dumps(dict(game=path,step=step,gold=gold,results=outcomes,
                                       matched_alpha=alpha,protected_rms=target,
                                       matched_rms=rms(matched,base)))+'\\n')
        file.flush()
        print(Path(path).parent.parent.name,'done',flush=True)
'''
(path/'geometry_logit.py').write_text(src)
