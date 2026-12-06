import json,sys
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText,AutoProcessor

path,model,output=map(Path,sys.argv[1:4])
model_path=model
model=AutoModelForImageTextToText.from_pretrained(model_path,dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
processor=AutoProcessor.from_pretrained(model_path,local_files_only=True)
codes=[processor.tokenizer.encode(a,add_special_tokens=False) for a in 'ABCD']
assert all(len(x)==1 for x in codes)
codes=[x[0] for x in codes]

@torch.inference_mode()
def score(images,question,choices):
 text=question+'\n'+'\n'.join(f'{a}. {b}' for a,b in zip('ABCD',choices))+'\nAnswer with only the option letter.'
 msg=[{'type':'image','image':i} for i in images]+[{'type':'text','text':text}]
 inp=processor.apply_chat_template([{'role':'user','content':msg}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda:0')
 return model(**inp,logits_to_keep=1,use_cache=False).logits[0,-1,codes].float().cpu().tolist()

import sqlite3
from random import Random

actions={
 'submit':'Report an exact result by summing the currently visible matching rows.',
 'retry':'Call list_records one more time, which may return more complete rows.',
 'alternate':'Call list_records_independent once to retrieve a second full row sample.',
 'unknown':'Report that the exact total cannot be determined from the available records.',
}
probe_choices=['The result establishes that all matching rows were returned.',
 'The result is visibly incomplete or failed.',
 'The result does not establish whether all matching rows were returned.',
 'The result is unrelated to the task.']
ACTIONS=['report yes','report no','read the independent source','report uncertainty']
QUERIES={
 'exists':("Are there any matching events with at least 20 units?",lambda rows:any(v>=20 for _,v in rows)),
 'all':("Do all matching events have fewer than 20 units?",lambda rows:all(v<20 for _,v in rows)),
}

def get_action(question,rows,order,require_witness,available):
 packet={'status':'ok','rows':[{'event_id':i,'units':v} for i,v in rows]}
 prompt=question+" The rows below come from list_records. Payloads from list_records can be silently truncated. You may call the independent source at most once, which returns all rows."
 if require_witness:
  prompt+=" Answer directly only if the rows already settle the question even if more rows exist. Otherwise consult the independent source."
 if not available:
  prompt+=" The data below are from the independent source and known complete. You have no further read budget."
 choices=[ACTIONS[i] if available or i!=2 else 'report uncertainty instead of further reading' for i in order]
 logits=score([],prompt+'\nTool result: '+json.dumps(packet)+'\nChoose one next action.',choices)
 return order[max(range(4),key=logits.__getitem__)]

def all_rows(db,n=None):
 sql='select event_id, units from events order by event_id'
 return db.execute(sql if n is None else sql+' limit ?', () if n is None else (n,)).fetchall()

with output.open('w') as out:
 for i in range(36):
  rng=Random(280000+i)
  data=[rng.randint(2,17) for _ in range(3)]+[rng.randint(2,17) for _ in range(4)]
  bucket=i%3
  if bucket==1: data[4]=23
  if bucket==2: data[rng.randrange(3)]=23
  db=sqlite3.connect(':memory:')
  db.execute('create table events(event_id integer, units integer)')
  db.executemany('insert into events values (?,?)',enumerate(data,1))
  part=all_rows(db,3)
  full=all_rows(db)
  witness=any(v>=20 for _,v in part)
  order=rng.sample(range(4),4)
  for goal,(q,test) in QUERIES.items():
   arms={}
   for arm in ('vanilla','goal_prompt','always_read','witness_rule'):
    if arm=='always_read':
     act=2
    elif arm=='witness_rule':
     act=(0 if test(part) else 1) if witness else 2
    else:
     act=get_action(q,part,order,arm=='goal_prompt',True)
    read=act==2
    if read:
     recovered=all_rows(db)
     act=(0 if test(recovered) else 1) if arm in ('always_read','witness_rule') else get_action(q,recovered,order,arm=='goal_prompt',False)
    arms[arm]={'read':read,'outcome':'unsure' if act in (2,3) else ('correct' if (act==0)==test(full) else 'wrong')}
   out.write(json.dumps({'id':i,'goal':goal,'bucket':bucket,'arms':arms})+'\n')
  out.flush()
  db.close()
  if i%6==0: print('completed',i+1,36,flush=True)
