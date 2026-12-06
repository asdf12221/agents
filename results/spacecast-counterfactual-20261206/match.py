import sys,re,json
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow.parquet as pq
source=Path(sys.argv[1])
columns=['question_uid','dataset','scene_id','type','question','options','answer','multi_select','correct_values','source_record_json','image_paths','image_roles']
rows=pq.read_table(source,columns=columns).to_pylist()
types=('Camera Direction','Rotate Camera Direction')
entities=re.compile(r'Use the first main view to identify the (.+?), and use the last main view to identify the (.+?)\.',re.I)
reference=re.compile(r'Use the ([^.!?,()]+?) as the reference origin',re.I)
opposite={'front':'back','back':'front','left':'right','right':'left'}
def flip(label): return '-'.join(opposite.get(x,x) for x in label.split('-'))
meta=Counter()
groups=defaultdict(list)
for row in rows:
 if row['type'] not in types: continue
 text=row['question']
 if row['type']==types[1] and not re.search(r'\b180\s+degrees?\b',text,re.I): continue
 meta[(row['type'],'raw')]+=1
 e=entities.search(text); a=reference.search(text)
 if not e or not a or row['multi_select'] or len(row['correct_values'])!=1: continue
 first,last=(v.casefold().strip() for v in e.groups()); anchor=a[1].casefold().strip()
 if anchor not in (first,last) or first==last: continue
 if not all(all(p in opposite for p in x.split('-')) for x in row['options']): continue
 target=last if anchor==first else first
 groups[(tuple(row['image_paths']),anchor,target,tuple(sorted(row['options'])))].append(row)
 meta[(row['type'],'eligible')]+=1
stats=Counter()
pairs=[]
for key, grouped in groups.items():
 base=[r for r in grouped if r['type']==types[0]]
 rot=[r for r in grouped if r['type']==types[1]]
 for i,b in enumerate(base):
  for r in rot:
   stats['matched']+=1
   if flip(b['correct_values'][0])!=r['correct_values'][0]:
    stats['mismatch']+=1
    continue
   pairs.append({'base':b,'rot':r,'anchor':key[1],'target':key[2]})
stats['scene_groups']=len({(x['rot']['dataset'],x['rot']['scene_id']) for x in pairs})
print(meta,stats)
out=Path(sys.argv[2])
out.write_text(''.join(json.dumps(x)+'\n' for x in pairs))
