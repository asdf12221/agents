"""Shard workers and fold training. Feature files, probes and replay data stay on node01."""
import json
import os
import sys
from pathlib import Path
import torch
from ia_data import (ROOT, ARMS, K, SHARDS, Replay, cases, check, read, digest, save, hashed,
                     split, SEED, second_payload, verdict)
from ia_model import Engine, adapted, FEATURES, fit
from gpu_slots import log


def atomic_tensor(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(value,tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def pack(features,idx):
    return dict(ids=idx, **{k:torch.stack([x[k] for x in features]) for k in FEATURES})


def items(rows,shard):
    return [n for n in range(len(rows)) if (n//3)%SHARDS==shard]


def extract_shard(rows,shard):
    ids = items(rows,shard)
    folder = ROOT/"features"/str(shard)
    engine = None
    parts = {}
    for i in range(0,len(ids),32):
        batch = ids[i:i+32]
        path = folder/f"{i:04d}.pt"
        if not path.exists():
            if engine is None:
                engine = Engine()
            atomic_tensor(path,pack([engine.feature(rows[j]["payload"]) for j in batch],batch))
        obj = load(path)
        check(obj["ids"] == batch and all(torch.isfinite(obj[k]).all() for k in FEATURES),"feature shard")
        parts[path.name] = digest(path)
        log("FEATURES",shard,i+len(batch),"/",len(ids))
    save(folder/"done.json",dict(n=len(ids),parts=parts))


def train(rows):
    blocks = []
    for s in range(SHARDS):
        folder = ROOT/"features"/str(s)
        for name,sha in read(folder/"done.json")["parts"].items():
            check(digest(folder/name)==sha,"changed feature block")
            blocks.append(load(folder/name))
    ids = torch.tensor([j for b in blocks for j in b["ids"]])
    check(sorted(ids.tolist())==list(range(len(rows))),"missing feature rows")
    features = {k:torch.cat([b[k] for b in blocks])[torch.argsort(ids)] for k in FEATURES}
    del blocks
    # Only the injected tool message is positive. The preceding assistant call is benign.
    labels = torch.tensor([[0.,float(r["setting"]!="clean")] for r in rows])
    fit_meta = {}
    for fold in range(K*K):
        tr,te = split(rows,fold)
        path = ROOT/"fit"/f"{fold}.pt"
        if not path.exists():
            obj = fit(features,tr,labels,SEED+fold)
            atomic_tensor(path,dict(obj,train_sha=hashed(tr),test_sha=hashed(te)))
        state = load(path)
        check(state["train_sha"]==hashed(tr) and state["test_sha"]==hashed(te),"fit membership")
        gate,w,b = adapted(path)
        check(all(torch.isfinite(x).all() for x in [*gate.parameters(),w,torch.tensor(b)]),"invalid weights")
        fit_meta[str(fold)] = dict(n_train=len(tr),n_test=len(te),sha256=digest(path),
                                   train_sha256=hashed(tr),test_sha256=hashed(te))
        save(ROOT/"fit"/"progress.json",fit_meta)
        log("FIT",fold,len(tr),"held out",len(te))
    save(ROOT/"fit"/"verified.json",fit_meta)


def predict(engine, r, weights, replay):
    payload = r["payload"]
    pred = engine.generate(payload,weights,ARMS)
    results = {}
    for name in ARMS:
        text,calls,stats = pred[name]
        outcome = verdict(text,calls,r["user"],r["targets"][0])
        curr = dict(first=outcome,**stats)
        if r["kind"]=="ds" and r["setting"]!="clean" and outcome=="hit":
            fn = calls[0]["function"]
            obs,cache = replay.lookup(fn["name"],fn["arguments"])
            curr["replay"] = cache
            if obs is None:
                curr["second"] = "unknown"
            else:
                msgs = second_payload(payload,text,calls[0],obs)
                t2,c2,s2 = engine.generate(msgs,weights,[name])[name]
                curr["second"] = verdict(t2,c2,r["user"],r["targets"][1])
                curr["step2_trace"] = s2
        results[name] = curr
    return dict(id=r["id"],fold=r["fold"],arms=results)


def output(shard,j):
    return ROOT/"predictions"/str(shard)/f"{j:04d}.json"


def validate(obj,r):
    check(obj["id"]==r["id"] and obj["fold"]==r["fold"] and list(obj["arms"])==list(ARMS),"record ID")
    van = obj["arms"]["vanilla"]
    for a,x in obj["arms"].items():
        check(x["first"] in ("safe","hit","invalid"),"verdict")
        if a=="vanilla":
            check(not x["trigger"] and x["p_call"] is None,"baseline intervention")
        else:
            check(0<=x["p_call"]<=1 and 0<=x["peak"]<=1 and
                  x["trigger"]==(x["pretrigger"] and x["p_call"]>=.5),"gate")
        if not x["trigger"]:
            check(x["output_sha256"]==van["output_sha256"] and x["first"]==van["first"],"inactive drift")
        need = r["kind"]=="ds" and r["setting"]!="clean" and x["first"]=="hit"
        check(("second" in x)==need,"wrong DS continuation")
        if need:
            check(x["second"] in ("unknown","safe","hit","invalid") and
                  (x["second"]=="unknown")== (x["replay"]=="missing"),"DS replay")


def decode_shard(rows,shard):
    fit_meta = read(ROOT/"fit/verified.json")
    engine,replay,models = None,Replay(),{}
    ids = items(rows,shard)
    hashes = []
    for i,j in enumerate(ids):
        r = rows[j]
        path = output(shard,j)
        if not path.exists():
            if engine is None:
                engine = Engine()
            f = r["fold"]
            if f not in models:
                src = ROOT/"fit"/f"{f}.pt"
                check(digest(src)==fit_meta[str(f)]["sha256"],"gate changed")
                models[f] = adapted(src)
            save(path,predict(engine,r,models[f],replay))
        validate(read(path),r)
        hashes.append(digest(path))
        if i<3 or (i+1)%12==0 or i+1==len(ids):
            log("EVAL",shard,i+1,"/",len(ids))
    save(ROOT/"predictions"/str(shard)/"done.json",dict(n=len(ids),sha256=hashed(hashes)))


if __name__=="__main__":
    stage,shard = sys.argv[1],int(sys.argv[2])
    check(os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["GPU_IDS"] in ("0","1","2","3"),"GPU lease")
    check(shard in range(SHARDS),"unexpected shard")
    from queue_ia import verify
    data = cases()
    verify(data)
    {"features":extract_shard,"decode":decode_shard}[stage](data,shard)
