import json
from pathlib import Path
import sys

for path in map(Path,sys.argv[1:]):
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    paired={}
    for row in rows:
        paired.setdefault(row['seed'],{})[row['changed']]=row['results']
    pairs=[v for v in paired.values() if len(v)==2]
    if pairs:
        print(path.name,len(pairs),'pairs')
        for m in pairs[0][True]:
            print(m,dict(changed=sum(p[True][m]['full'] for p in pairs),
                         stable=sum(p[False][m]['full'] for p in pairs),
                         paired=sum(p[True][m]['full'] and p[False][m]['full'] for p in pairs),
                         stale=sum(p[True][m]['stale'] for p in pairs),
                         preserve=sum(p[True][m]['control'] and p[False][m]['control'] for p in pairs)))
