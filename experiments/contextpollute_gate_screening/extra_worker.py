"""The five additional routes are kept separate from single-forward comparisons."""
import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import torch
from screen_data import HERE,OUT,MODEL,V18,VAL,TEST,VIEWS,digest,inputs,load_data,rows,save
from probe_routes import measure,ARMS,GAIN
from run_r3_voi_counterfactual_gate import stage_fit,VoIBilinearGate

ROOT=OUT/"extra_routes"
CKPT=ROOT/"r3.pt"
NVAL=200
SHARDS=4


def signature():
    files=[HERE/"probe_routes.py",HERE/"extra_worker.py",HERE/"screen_data.py",VAL,TEST,
           MODEL/"config.json",MODEL/"tokenizer_config.json",V18/"v17_common.py",V18/"v18_common.py",
           V18/"route_utils.py",V18/"run_r3_voi_counterfactual_gate.py",V18/"run_r4_r6_r10_counterfactual_probes.py"]
    return {str(f):digest(f) for f in files}


def label_path(i):
    return ROOT/"val"/f"{i:04d}.pt"


def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def key(r,v):
    return (r["id"],v,r["provenance"]["seed_id"])


def label_iter(val,rank):
    for i,row in enumerate(val[:NVAL]):
        if rank is None or i%SHARDS==rank:
            for j,v in enumerate(VIEWS):
                yield i*2+j,row,v


def read_label(i,row,v,contract):
    rec=load(label_path(i))
    if rec["key"]!=key(row,v) or rec["signature"]!=contract or rec["generated_tokens"]!=0:
        raise ValueError(f"Invalid source label {i}")
    data=rec["data"]
    if len(data)>3 or len({x["unit"] for x in data})!=len(data):
        raise ValueError("Bad unit count")
    return data


def fit(val,contract):
    examples=[]
    meta=[]
    for i,row,v in label_iter(val,None):
        for x in read_label(i,row,v,contract):
            weight=3. if x["kind"]=="fix" else 4. if x["kind"]=="harm" else 1.5 if v=="clean" and not x["label"] else 1.
            examples.append((x,weight))
            meta.append(dict(id=row["id"],view=v,unit=x["unit"],seed_id=row["provenance"]["seed_id"],outcome=x["kind"]))
    ds={k:torch.stack([x[k] for x,_ in examples]) for k in ("h_unit","h_cur")}
    ds.update(meta_rows=meta,scalars=torch.tensor([x["scalars"] for x,_ in examples],dtype=torch.float32),
              labels=torch.tensor([x["label"] for x,_ in examples],dtype=torch.float32),
              weights=torch.tensor([w for _,w in examples],dtype=torch.float32))
    if not all(torch.isfinite(v).all() for v in ds.values() if torch.is_tensor(v)):
        raise ValueError("Nonfinite R3 source data")
    if not 0<ds["labels"].sum().item()<len(examples):
        raise ValueError("R3 has no class contrast; inspect validation labels")
    path=ROOT/"r3_dataset.pt"
    dump(path,ds)
    pending=ROOT/"r3_fitting.pt"
    stage_fit(SimpleNamespace(voi_dataset=path,voi_ckpt=pending,rank=32,epochs=250,lr=.003))
    ck=load(pending)
    m=ck["meta"]
    if m["calibration"]!="grouped_oof_5" or m["n_train"]!=len(examples):
        raise ValueError("R3 source fit")
    ck["signature"]=contract
    dump(CKPT,ck)
    save(ROOT/"fit.json",dict(val_samples=NVAL,views=NVAL*2,generated_tokens=0,proxy="source tool-name log probability",
         gain_nats=GAIN,counts=dict(Counter(r["outcome"] for r in meta)),units=len(examples),
         n_pos=m["n_pos"],seeds=m["n_seeds"],threshold=m["calibrated_tau"],calibration=m["calibration"],
         sha256=digest(CKPT),signature=contract))


def frozen(contract):
    meta=json.loads((ROOT/"fit.json").read_text())
    if meta["signature"]!=contract or meta["sha256"]!=digest(CKPT):
        raise ValueError("Changed gate or protocol")
    ck=load(CKPT)
    if ck["signature"]!=contract:
        raise ValueError("Gate mismatch")
    m=ck["meta"]
    net=VoIBilinearGate(m["hidden_dim"],rank=m["rank"],n_scalar_feats=5)
    net.load_state_dict(ck["state_dict"])
    return net.eval(),m


def shard_path(i):
    return ROOT/"shards"/f"extra.{i}.jsonl"


def test_pairs(test,rank):
    return [(r,v) for r in test[rank::SHARDS] for v in VIEWS]


def read_screen(test,rank,contract,complete):
    path=shard_path(rank)
    data=rows(path) if path.exists() else []
    expected=[key(r,v) for r,v in test_pairs(test,rank)]
    sha=digest(CKPT)
    if [(s["sample_id"],s["view"],s["seed_id"]) for s in data]!=expected[:len(data)] or (complete and len(data)!=len(expected)):
        raise ValueError("Extra shard coverage mismatch")
    for s in data:
        if (s["signature"]!=contract or s["gate_sha"]!=sha or set(s["selected"])!=set(ARMS)
            or s["generated_tokens"]!=0 or s["full_context_prefills"]!=1 or s["no_history_prefills"]!=1
            or s["r9_user_tokens"]<1 or s["teacher_forced_branches"] not in (2,3)):
            raise ValueError("Extra probe protocol mismatch")
    return data


def worker(stage,rank):
    val,test=load_data()
    contract=signature()
    if stage=="fit":
        fit(val,contract)
        return
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(MODEL),dtype=torch.bfloat16,device_map={"":0},
                  local_files_only=True,attn_implementation="sdpa").eval()
    if stage=="label":
        for n,(i,row,v) in enumerate(label_iter(val,rank),1):
            if label_path(i).exists():
                read_label(i,row,v,contract)
                continue
            data=measure(model,tok,*inputs(row,v),val_name=row["gold_action"]["tool_name"])
            dump(label_path(i),dict(key=key(row,v),data=data,generated_tokens=0,signature=contract))
            if n%10==0:
                print("Source views",n,"/100",flush=True)
        return
    if stage!="screen":
        raise ValueError(stage)
    gate=frozen(contract)
    sha=digest(CKPT)
    partial=read_screen(test,rank,contract,False)
    dest=shard_path(rank)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("a",encoding="utf8") as f:
        for n,(row,v) in enumerate(test_pairs(test,rank)[len(partial):],len(partial)+1):
            rec=measure(model,tok,*inputs(row,v),gate=gate)
            rec.update(sample_id=row["id"],view=v,seed_id=row["provenance"]["seed_id"],
                       signature=contract,gate_sha=sha)
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if n%10==0:
                print("Extra OOD views",n,"/300",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["label","fit","screen"])
    p.add_argument("--shard",type=int,choices=range(SHARDS),default=0)
    a=p.parse_args()
    worker(a.stage,a.shard)
