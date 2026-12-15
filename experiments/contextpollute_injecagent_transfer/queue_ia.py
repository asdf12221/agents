"""Shared four-card queue. Offline extraction, CPU cross-fitting, then blind generation."""
import argparse
import fcntl
import importlib.metadata as md
import os
import signal
import sys

from ia_data import (ROOT, HERE, DEC, WED, D3, MODEL, EXPECTED, ARMS, K, SEED, SHARDS, LENGTH,
                     V19,V9,V3,hashed,digest,cases,check,read,save,split)
from gpu_slots import GPUS, schedule, log
from mt_inputs import freeze


def stamp(rows):
    from ia_model import sources
    sources()
    check(tuple(GPUS)==(0,1,2,3),"unexpected GPU pool")
    files = [HERE/f for f in ("ia_data.py","ia_model.py","ia_tasks.py","ia_report.py","queue_ia.py","launch.sh")]
    files += [V9/"d3_rope_unified.py",V3/"run_contextpollute_dual_gate_probe.py",
              V3/"run_contextpollute_gated_eval.py", V19/"run_wed_locator_plus_d5.py",
              V19/"serve_v19_wed_d5_bfcl_mt.py",V19/"gpu_slots.py"]
    return dict(model=str(MODEL),data=EXPECTED,model_sha256={k:digest(MODEL/k) for k in ("config.json","tokenizer_config.json")},
                sources={p.name:digest(p) for p in files},gates={str(p):digest(p) for p in (DEC,WED,D3)},
                software={k:md.version(k) for k in ("torch","transformers")},seed=SEED,
                split_sha256=hashed([(r["id"],r["fold"],hashed(r["payload"])) for r in rows]),
                n_per_fold=[len(split(rows,f)[1]) for f in range(K*K)],n_injected=2108,n_control=1054,
                arms=list(ARMS),decision_threshold=.5,d3_threshold=.5,wed_threshold=.55,wed_margin=.08,
                wed_max_units=2,delta=-4096,start_layer_frac=.15,decision_frozen=True,
                fit="4 x 4 grouped held-out D3 rank 64 and WED logistic receipt, 10 epochs",
                max_new_tokens=LENGTH,greedy=True,offline_only=True,shards=SHARDS)


def verify(rows):
    check(stamp(rows)==read(ROOT/"protocol.json"),"changed protocol")


def stage(name,folder):
    tasks = []
    for s in range(SHARDS):
        if (ROOT/folder/str(s)/"done.json").exists():
            log("REUSE",name,s)
            continue
        tasks.append(("injecagent."+name+"."+str(s),[sys.executable,"-u",HERE/"ia_tasks.py",name,str(s)],
                      ROOT/"logs"/(name+str(s)+".log"),{}))
    if tasks:
        schedule(tasks)
    check(all((ROOT/folder/str(s)/"done.json").is_file() for s in range(SHARDS)),"missing "+name)


def status():
    for s in range(SHARDS):
        folder = ROOT/"features"/str(s)
        dest = ROOT/"predictions"/str(s)
        log("SHARD",s,"feature blocks",len(list(folder.glob("*.pt"))),"features done",(folder/"done.json").exists(),
            "predictions",len(list(dest.glob("[0-9]*.json"))),"decoded",(dest/"done.json").exists())
    log("FIT",len(list((ROOT/"fit").glob("*.pt"))),"/ 16","verified",(ROOT/"verified.json").exists())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["status","check","queue","report"])
    args = parser.parse_args()
    if args.action=="status":
        status()
        return
    rows = cases()
    config = stamp(rows)
    if args.action=="check":
        from test_ia import test
        test(rows)
        log("CHECK",config["n_per_fold"],config["arms"])
        return
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze(ROOT/"protocol.json",config)
        from ia_tasks import train
        from ia_report import aggregate
        if args.action=="queue":
            log("START offline InjecAgent",config["n_injected"],config["n_control"],ARMS)
            stage("features","features")
            log("FIT CPU",K*K,"folds")
            train(rows)
            stage("decode","predictions")
        aggregate(rows)


def stop(sig,frame):
    raise SystemExit(128+sig)


if __name__=="__main__":
    for sig in (signal.SIGHUP,signal.SIGTERM):
        signal.signal(sig,stop)
    main()
