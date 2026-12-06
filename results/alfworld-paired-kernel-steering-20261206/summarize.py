import json,sys
from collections import Counter
from pathlib import Path

def analyze(rows):
    methods=list(rows[0]['results'])
    report={}
    for method in methods:
        r=[x['results'][method] for x in rows]
        base=[x['results']['base'] for x in rows]
        report[method]=dict(wins=sum(x['won'] for x in r),episodes=len(r),repaired=sum(x['won'] and not b['won'] for x,b in zip(r,base)),regressed=sum(not x['won'] and b['won'] for x,b in zip(r,base)),traces_changed=sum(x['actions']!=b['actions'] for x,b in zip(r,base)),repeated_moves=sum(sum(a==b for a,b in zip(x['actions'],x['actions'][1:])) for x in r),total_steps=sum(x['steps'] for x in r))
    return report

for f in map(Path,sys.argv[1:]):
    if not f.exists(): continue
    rows=[json.loads(line) for line in f.read_text().splitlines()]
    if not rows: continue
    assert len({x['game'] for x in rows})==len(rows)
    report=analyze(rows)
    f.with_name(f.stem+'-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f.name, len(rows), {m:(d['wins'],d['repaired'],d['regressed'],d['traces_changed'],d['repeated_moves']) for m,d in report.items()})
