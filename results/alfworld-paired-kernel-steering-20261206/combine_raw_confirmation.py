from collections import defaultdict
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
expected=json.loads((root/'raw_confirmation_split.json').read_text())
rows={}
for path in sorted(root.glob('raw_confirmation_[0-3].jsonl')):
    for line in path.read_text().splitlines():
        row=json.loads(line)
        game=row['game']
        assert game in expected and game not in rows
        rows[game]=row
ordered=[rows[x] for x in expected if x in rows]
if not ordered:
    sys.exit('Waiting for the first completed game')
layout=defaultdict(list)
for row in ordered:
    layout[Path(row['game']).parent.parent.name.rsplit('-',1)[-1]].append(row)
def stats(rows):
    out={}
    for method in ('base','prompt','unprojected','random'):
        wins=[(r['results']['base']['won'],r['results'][method]['won']) for r in rows]
        out[method]=dict(wins=sum(y for _,y in wins),
                         repaired=sum(not a and b for a,b in wins),
                         regressed=sum(a and not b for a,b in wins))
    return out
overall=stats(ordered)
print('Done',len(rows),'of',len(expected),'total',overall)
for key, cases in sorted(layout.items()):
    print('Layout',key,len(cases),{k:x['wins'] for k,x in stats(cases).items()})
if len(rows)==len(expected):
    target=root/'raw_confirmation.jsonl'
    target.write_text(''.join(json.dumps(row)+'\n' for row in ordered))
    (root/'raw_confirmation_summary.json').write_text(json.dumps(
        dict(total=len(rows),overall=overall,by_layout={k:stats(v) for k,v in layout.items()}),
        indent=2))

