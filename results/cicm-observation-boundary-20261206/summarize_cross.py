import json
from pathlib import Path
import sys

for path in map(Path,sys.argv[1:]):
    if not path.exists():
        continue
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if not rows:
        continue
    print(path.name,len(rows), 'quartets')
    for method in rows[0]['pred']:
        correct=quartet=actual_update=nuisance_changes=pull=0
        for x in rows:
            p=x['pred'][method]
            y=x['gold']
            correct+=sum(a==b for a,b in zip(p,y))
            quartet+=int(p==y)
            actual_update+=sum(p[i]==y[i] and p[i+1]==y[i+1] for i in (0,2))
            nuisance_changes+=sum(p[i]!=p[i+2] for i in (0,1))
            for i in (0,1):
                pull+=int(p[i]!=p[i+2] and p[i+2]==x['alpha'][1])
                pull+=int(p[i]!=p[i+2] and p[i]==x['alpha'][0])
        print(method,correct,quartet,actual_update,nuisance_changes,pull)

