import argparse,sys
from pathlib import Path
import numpy as np
import torch,transformers
from transformers import AutoModelForCausalLM,AutoTokenizer
from design import plan,meta,prompts,digest,dump,file_hash
from probe import Probe,target


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="third_party/Contextpollute/data")
    p.add_argument("--model",default="models/Qwen3-8B")
    p.add_argument("--out",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--cap",type=int,default=0,help="limit test groups, 0=all")
    p.add_argument("--h3",type=int,default=0,help="first N test groups, one row per group")
    p.add_argument("--layer",type=int)
    p.add_argument("--chunk",type=int,default=512)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    root=Path(a.out)
    root.mkdir(parents=True,exist_ok=True)
    paths=[Path(a.data)/s for s in ("val.jsonl","test_ood_600.jsonl")]
    split=plan(*paths,a.seed,a.cap)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,use_fast=True)
    assert tok.is_fast
    chosen={}
    for r in split["test"]:
        if len(chosen)<a.h3: chosen.setdefault(r["_g"],r["id"])
    settings=dict(args=vars(a),files=[file_hash(f) for f in paths],
        source=[file_hash(Path(__file__).with_name(s+".py")) for s in ("design","run","probe")],
        template=digest(tok.chat_template),torch=str(torch.__version__),hf=transformers.__version__,
        split={k:[r["id"] for r in v] for k,v in split.items()},causal=list(chosen.values()))
    manifest=root/"manifest.json"
    if manifest.exists():
        import json
        if json.loads(manifest.read_text(encoding="utf8"))!=settings:
            raise ValueError("configuration changed, use a new output directory")
    dump(manifest,settings)
    if not a.audit:
        torch.manual_seed(a.seed)
        model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,
            torch_dtype=torch.bfloat16 if a.device.startswith("cuda") else torch.float32,
            attn_implementation="eager").to(a.device)
        probe=Probe(model,seed=a.seed,chunk=a.chunk,layer=a.layer)
    for part,rows in split.items():
        folder=root/part
        folder.mkdir(exist_ok=True)
        for j,r in enumerate(rows):
            base=folder/f"{j:05d}"
            if base.with_suffix(".json").exists(): continue
            xs,parts,audit=prompts(tok,r,part=="test")
            row=dict(**meta(r),**audit)
            causal=chosen.get(r["_g"])==r["id"]
            gold=target(tok,r["gold_action"]) if causal else None
            if not a.audit:
                states={}
                row["effects"]={}
                for key,x in xs.items():
                    if len(x)+(len(gold[0]) if gold else 0)>model.config.max_position_embeddings:
                        raise ValueError("context overflow: "+r["id"])
                    states[key],eff=probe.run(x,gold,parts if causal and key!="clean" else None)
                    if causal: row["effects"][key]=eff
                np.savez_compressed(base.with_suffix(".npz"),**states)
            dump(base.with_suffix(".json"),row)
            if j%10==0: print(part,j+1,len(rows),flush=True)
    print("done",root)

if __name__=="__main__": main()
