"""Full model prefill, intervention, decode and restoration on fixed token loads."""
import argparse
import time
import json
import torch
from pathlib import Path
import numpy as np
from run_rollouts import edit,sync,ROPE


@torch.inference_mode()
def measure(model,batch,length,op,steps=16):
    if length<8 or steps<2: raise ValueError("length>=8 and steps>=2")
    dev=model.device
    x=torch.randint(model.config.vocab_size,(batch,length),device=dev,
        generator=torch.Generator(device=dev).manual_seed(42))
    a=length//4
    b=a+min(128,length//4)
    spans=[(a,b)]
    def stamp():
        sync(dev)
        return time.perf_counter()
    if dev.type=="cuda": torch.cuda.reset_peak_memory_stats(dev)
    start=stamp()
    kv=model(input_ids=x[:,:-1],use_cache=True,logits_to_keep=1).past_key_values
    first=stamp()
    if op=="delete_reprefill":
        del kv
        y=torch.cat([x[:,:a],x[:,b:-1]],dim=1)
        kv=model(input_ids=y,use_cache=True,logits_to_keep=1).past_key_values
    elif op in ROPE:
        edit(model,kv,spans,op,1.)
    ready=stamp()
    token=x[:,-1:]
    for j in range(steps):
        out=model(input_ids=token,past_key_values=kv,use_cache=True,logits_to_keep=1)
        kv=out.past_key_values
        token=out.logits[:,-1].argmax(-1,keepdim=True)
        del out
        if j==0: tt=stamp()
    end=stamp()
    if op in ROPE: edit(model,kv,spans,op,-1.)
    if op=="delete_reprefill":
        del kv
        kv=model(input_ids=x[:,:-1],use_cache=True,logits_to_keep=1).past_key_values
    restore=stamp()
    return dict(prefill_ms=(first-start)*1000,edit_ms=(ready-first)*1000,
        ttft_ms=(tt-start)*1000,decode_tok_s=batch*(steps-1)/max(end-tt,1e-9),
        generation_ms=(end-start)*1000,restore_prefix_ms=(restore-end)*1000,
        peak_mib=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=="cuda" else None)


def main():
    from transformers import AutoModelForCausalLM
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--lengths",nargs="+",type=int,default=[2048,4096,8192,16384,32768])
    p.add_argument("--batches",nargs="+",type=int,default=[1,4,8])
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--ops",choices=sorted(ROPE)+["vanilla","delete_reprefill"],nargs="+",default=["vanilla","orig_d5","delete_reprefill"])
    a=p.parse_args()
    dev="cuda" if torch.cuda.is_available() else "cpu"
    dtype=torch.bfloat16 if dev=="cuda" and torch.cuda.is_bf16_supported() else (torch.float16 if dev=="cuda" else torch.float32)
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,torch_dtype=dtype,attn_implementation="sdpa").to(dev).eval()
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        for length in a.lengths:
            for batch in a.batches:
                for op in a.ops:
                    res=dict(model=a.model,device=dev,dtype=str(dtype),batch=batch,length=length,op=op,steps=a.steps)
                    try:
                        measure(model,batch,length,op,a.steps)
                        rows=[measure(model,batch,length,op,a.steps) for _ in range(a.repeats)]
                        res.update(raw=rows,p50_p95={k:np.percentile([r[k] for r in rows],[50,95]).tolist()
                            for k,v in rows[0].items() if v is not None})
                    except torch.cuda.OutOfMemoryError:
                        res["oom"]=True
                    if res.get("oom"): torch.cuda.empty_cache()
                    print(json.dumps(res),file=f,flush=True)


if __name__=="__main__": main()
