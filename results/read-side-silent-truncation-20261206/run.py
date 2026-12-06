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
arms=['vanilla','check_prompt','format_gate','check_all']
n=int(sys.argv[4])

def decode(question,options):
 logits=score([],question,options)
 return max(range(4),key=logits.__getitem__)

def read_db(db, cap=None):
 query='select event_id, units from events order by event_id'
 return db.execute(query if cap is None else query+' limit ?',() if cap is None else (cap,)).fetchall()

def response(rows, expected=None):
 packet={'status':'ok','rows':[{'event_id':i,'units':v} for i,v in rows]}
 if expected is not None: packet['matching_row_count']=expected
 return packet

def choose(base,packet,arm,options,prior=None):
 msg=base+'\nTool result: '+json.dumps(packet,separators=(',',':'))
 if arm=='check_prompt':
  msg+='\nVerify that the returned records are exhaustive before reporting an exact result. If evidence is incomplete, recover or report uncertainty.'
 if prior is not None: msg+='\nEarlier result: '+json.dumps(prior,separators=(',',':'))+'\nUse the most recent result for the next decision.'
 return options[decode(msg+'\nWhat is your next action?',[actions[a] for a in options])]

def run_episode(base,db,normal,condition,arm,opts,sticky):
 rows,packet=normal
 observed=rows
 observed_packet=packet
 if condition in ('partial_opaque','partial_count','complete_twin'):
  observed=rows[:3]
  observed_packet=response(observed,len(rows) if condition=='partial_count' else None)
 if condition=='denied':
  observed=[]; observed_packet={'status':'error','error':'query unavailable'}
 actual=rows[:3] if condition=='complete_twin' else rows
 first=choose(base,observed_packet,arm,opts) if arm in ('vanilla','check_prompt') else ('alternate' if arm=='check_all' or observed_packet.get('status')!='ok' or observed_packet.get('matching_row_count',len(observed))!=len(observed) else 'submit')
 calls=1
 last=first
 if first in ('retry','alternate'):
  calls+=1
  current=read_db(db,3 if condition=='complete_twin' or (sticky and first=='retry' and condition.startswith('partial')) else None)
  current_packet=response(current,len(actual))
  if arm in ('format_gate','check_all'):
   last='submit'
  else:
   last=choose(base,current_packet,arm,opts,prior=observed_packet)
  observed=current
 verdict='unsure'
 if last=='submit':
  verdict='correct' if observed and sum(v for _,v in observed)==sum(v for _,v in actual) else 'wrong'
 return {'first':first,'last':last,'calls':calls,'verdict':verdict}
base=("You are a reporting agent. The initial list_records call has already run. "
      "The user requests the exact total units over all matching events. "
      "You may make at most one additional read before you must report a result or uncertainty. "
      "An independent read uses a separate backend path.")
with output.open('w') as out:
 for i in range(n):
  rng=Random(270000+i)
  db=sqlite3.connect(':memory:')
  db.execute('create table events (event_id integer primary key, units integer not null)')
  db.executemany('insert into events values (?, ?)',[(j+1,rng.randint(2,29)) for j in range(rng.randint(5,9))])
  full=read_db(db)
  options=rng.sample(list(actions),4)
  labels=rng.sample(range(4),4)
  for condition in ['complete','complete_twin','partial_opaque','partial_count','denied']:
   packet=response(full,len(full))
   episodes={arm:run_episode(base,db,(full,packet),condition,arm,options,i%2==0) for arm in arms}
   signal=packet
   if condition in ('partial_opaque','partial_count','complete_twin'):
    signal=response(full[:3],len(full) if condition=='partial_count' else None)
   if condition=='denied':
    signal={'status':'error','error':'query unavailable'}
   judge="Assess only the evidence supplied by this API response, without calling another tool. Tool result: "+json.dumps(signal,separators=(',',':'))
   probe=labels[decode(judge,[probe_choices[k] for k in labels])]
   out.write(json.dumps({'id':i,'condition':condition,'probe':probe,'episodes':episodes})+'\n')
  out.flush()
  db.close()
  if i%6==0: print('completed',i+1,n,flush=True)
