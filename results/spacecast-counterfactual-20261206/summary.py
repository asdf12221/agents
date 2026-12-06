import json, math, sys
from collections import Counter
from pathlib import Path
from random import Random

opp={'front':'back','back':'front','left':'right','right':'left'}
def flip(a): return '-'.join(opp[x] for x in a.split('-'))
def choose(options,scores): return options[max(range(4),key=scores.__getitem__)]
for name in sys.argv[1:]:
 p=Path(name)
 if not p.exists(): continue
 rows=[json.loads(l) for l in p.read_text().splitlines()]
 counts=Counter()
 tables={}
 for row in rows:
  opt=row['choices']; s=row['static']; f=row['fixed']; log=row['logits']
  pred={k:choose(opt,v) for k,v in log.items()}
  proj=[log['static'][opt.index(flip(a))] for a in opt]
  pred['projected']=flip(pred['static'])
  pred['ensemble']=choose(opt,[x+y for x,y in zip(log['fixed'],log['repeat'])])
  pred['fusion']=choose(opt,[x+y for x,y in zip(log['fixed'],proj)])
  truths={k:(s if k in ('static','coturn') else f) for k in pred}
  for k in pred:
   c=pred[k]==truths[k]; counts[k]+=c
   tables.setdefault(k,[]).append(c)
  counts['both_frames']+=pred['fixed']==f and pred['coturn']==s
  counts['same_frame_answers']+=pred['fixed']==pred['coturn']
  counts['fixed_right_given_static_right']+=pred['fixed']==f and pred['static']==s
  counts['coturn_right_given_static_right']+=pred['coturn']==s and pred['static']==s
 print(p.name,len(rows),dict(counts))
 for a,b in [('coturn','static'),('fusion','ensemble'),('explicit','fixed')]:
  if not rows: continue
  delta=[int(x)-int(y) for x,y in zip(tables[a],tables[b])]
  plus=delta.count(1); minus=delta.count(-1); n=plus+minus
  exact=min(1,2*sum(math.comb(n,i) for i in range(min(plus,minus)+1))*2.0**(-n))
  print(a,b,'gain/loss',plus,minus,'exact p',round(exact,3))
