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
 groups[(tuple(row['image_paths']),tuple(sorted((first,last))),None,tuple(sorted(row['options'])))].append(row)
 meta[(row['type'],'eligible')]+=1
stats=Counter()
pairs=[]
for key, grouped in groups.items():
 base=[r for r in grouped if r['type']==types[0]]
 rot=[r for r in grouped if r['type']==types[1]]
 for b in base:
  for r in rot:
   stats['matched']+=1
   fixed=r["correct_values"][0]; static=b["correct_values"][0]; swap=reference.search(b["question"])[1].casefold().strip()!=reference.search(r["question"])[1].casefold().strip()
   if (static if swap else flip(static))!=fixed:
    stats['mismatch']+=1
    continue
   anchor=reference.search(r["question"])[1].strip().casefold(); target=next(x for x in key[1] if x!=anchor)
   pairs.append({"uid":r["question_uid"],"scene":r["scene_id"],"dataset":r["dataset"],"question":r["question"],"choices":sorted(r["options"]),"static":flip(fixed),"fixed":fixed,"anchor":anchor,"target":target})
stats['scene_groups']=len({(x['dataset'],x['scene']) for x in pairs})
print(meta,stats)
out=Path(sys.argv[2])
out.write_text(''.join(json.dumps(x)+'\n' for x in pairs))
import hashlib
def order(item):
 return hashlib.sha256(item['uid'].encode()).hexdigest()
wanted={}
for item in sorted(pairs,key=order):
 wanted.setdefault((item['dataset'],item['scene']),item)
chosen=list(wanted.values())[:64]
wanted={x['uid']:x for x in chosen}
p=pq.ParquetFile(source)
for g in range(p.num_row_groups):
 ids=p.read_row_group(g,columns=['question_uid'])['question_uid'].to_pylist()
 selected=[(i,uid) for i,uid in enumerate(ids) if uid in wanted]
 if not selected: continue
 images=p.read_row_group(g,columns=['images'])['images']
 for i,uid in selected:
  imgs=images[i].as_py()
  wanted[uid]['n_images']=len(imgs)
  for j,img in enumerate(imgs): (out.parent/f'{uid}_{j}.jpg').write_bytes(img['bytes'])
assert chosen and all('n_images' in x for x in chosen)
out.write_text(''.join(json.dumps(x)+'\n' for x in chosen))
print('READY',len(chosen),flush=True)
