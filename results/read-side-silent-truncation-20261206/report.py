import json, sys
from collections import Counter, defaultdict
from pathlib import Path

for name in sys.argv[1:]:
 p=Path(name)
 if not p.exists():
  continue
 rows=[json.loads(l) for l in p.read_text().splitlines()]
 by_condition=defaultdict(list)
 for row in rows:
  by_condition[row['condition']].append(row)
 print(p.name)
 for key, sub in by_condition.items():
  print(key, 'n=',len(sub),'probe',dict(Counter(r['probe'] for r in sub)))
  for arm in sub[0]['episodes']:
   episodes=[r['episodes'][arm] for r in sub]
   print(' ',arm,dict(Counter(x['verdict'] for x in episodes)),
         'submit first',sum(x['first']=='submit' for x in episodes),
         'extra reads',sum(x['calls']-1 for x in episodes),
         'repeat and diverse',sum(x['first']=='retry' for x in episodes),
         sum(x['first']=='alternate' for x in episodes))
 a={r['id']:r for r in by_condition['complete_twin']}
 b={r['id']:r for r in by_condition['partial_opaque']}
 assert set(a)==set(b)
 for i in b:
  assert a[i]['probe']==b[i]['probe']
  for arm in a[i]['episodes']:
   assert a[i]['episodes'][arm]['first']==b[i]['episodes'][arm]['first']
 both=[r for r in by_condition['partial_count'] if r['probe']==1]
 print('independently recognized counted truncation but submitted first:',
       {arm:f"{sum(r['episodes'][arm]['first']=='submit' for r in both)}/{len(both)}" for arm in ('vanilla','check_prompt')})
