import json,sys
from collections import Counter
from pathlib import Path

for name in sys.argv[1:]:
 path=Path(name)
 if not path.exists():
  continue
 rows=[json.loads(x) for x in path.read_text().splitlines()]
 if not rows:
  continue
 print(path.name)
 assert len(rows)==len({(x['id'],x['goal']) for x in rows})
 for label,group in [('all',rows)]+[(str(i),[r for r in rows if r['bucket']==i]) for i in range(3)]:
  print(label,len(group))
  for arm in rows[0]['arms']:
   outcomes=Counter(r['arms'][arm]['outcome'] for r in group)
   reads=sum(r['arms'][arm]['read'] for r in group)
   print(arm,dict(outcomes),'extra_reads',reads)
