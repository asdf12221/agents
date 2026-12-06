import json,sys
from pathlib import Path

def load(path,n):
    runs=[json.loads(line) for line in path.read_text().splitlines()]
    if len(runs)!=n or len({r['id'] for r in runs})!=n:
        raise ValueError(f'Missing or duplicated rows: {path}')
    return [r['results'] for r in runs]

def score(rows,method):
    return {
        'success':sum(r[method] for r in rows),
        'repaired':sum(r[method] and not r['base'] for r in rows),
        'regressed':sum(r['base'] and not r[method] for r in rows)
    }

for prefix in (Path(x) for x in sys.argv[1:]):
    selection=load(prefix.with_name(prefix.name+'-selection.jsonl'),32)
    holdout=load(prefix.with_name(prefix.name+'-holdout.jsonl'),80)
    methods=list(selection[0])
    chosen={family:max((m for m in methods if m.startswith(family+'_')),key=lambda m:(score(selection,m)['success'],-float(m.split('_')[-1]))) for family in ('boundary','full')}
    report={'chosen':chosen,'selection':{m:score(selection,m) for m in methods},'holdout':{m:score(holdout,m) for m in methods}}
    prefix.with_name(prefix.name+'-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(prefix.name, {m:report['holdout'][m] for m in ('base','prompt','contrast',*chosen.values())})
