import io,json,re,sys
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

def prompts(row):
 q=row['question']
 pre=re.search(r'^.*?last main view to identify the .+?\.',q,re.I)[0]
 query=f" In which direction is the {row['target']} relative to the {row['anchor']}?"
 axis=" Use the first camera's axes: front is away from that camera, back is toward it, and left/right follow its view. Compare object centers on the floor plane."
 turn=" Imagine every object in the room rotates together 180 degrees clockwise around a vertical axis through the first camera's position."
 fixed=" The first camera remains at the same position and keeps its original viewing direction."
 return {
  'official':q,
  'static':pre+" Use the first camera's original position and viewing direction."+query+axis,
  'fixed':pre+turn+fixed+query+axis,
  'coturn':pre+turn+" The first camera remains at the same position and also rotates its viewing direction 180 degrees clockwise."+query+axis,
  'explicit':pre+turn+fixed+query+axis+" Infer the starting direction and reverse both horizontal components.",
  'repeat':pre+turn+" The first camera's pose does not change."+query+axis,
 }
from random import Random
rows=[json.loads(x) for x in path.read_text().splitlines()]
with output.open('w') as out:
 for i,row in enumerate(rows):
  images=[]
  for j in range(row['n_images']):
   with Image.open(path.parent/f"{row['uid']}_{j}.jpg") as im:
    img=im.convert('RGB')
    img.thumbnail((480,480),Image.Resampling.LANCZOS)
    images.append(img)
  queries=prompts(row)
  row['choices']=[row['choices'][j] for j in Random(row['uid']).sample(range(4),4)]
  row['logits']={}
  for k in ['static','fixed','coturn']:
   q=queries[k]
   row['logits'][k]=score(images,q,row['choices'])
   row['logits']['text_'+k]=score([],q,row['choices'])
  out.write(json.dumps(row)+'\n')
  out.flush()
  if i%5==0: print('completed',i+1,len(rows),flush=True)
