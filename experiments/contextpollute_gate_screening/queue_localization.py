"""The queue ends after scoring the locator. It has no generation stages."""
import os
import sys
import fcntl
from pathlib import Path
import subprocess as sp
import signal
import json
from screen_data import HERE,V3,OUT,MODEL,VAL,WED,TEST,load_data,rows
from gpu_slots import schedule,log

PY=sys.executable
GPU=[PY,"-u","-c",'import os,sys,runpy,torch; torch.cuda.set_per_process_memory_fraction(.90,0); sys.argv.pop(0); sys.path.insert(0,os.path.dirname(os.path.abspath(sys.argv[0]))); runpy.run_path(sys.argv[0],run_name="__main__")']


def cpu(*cmd):
    sp.run([PY,"-u",*map(str,cmd)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)


def stop(*args):
    raise SystemExit(130)


def main():
    if len(sys.argv)>1:
        raise SystemExit("Localization-only queue accepts no pipeline targets")
    if not TEST.exists() or not MODEL.is_dir():
        raise FileNotFoundError("Run from steering-agent root")
    os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    OUT.mkdir(parents=True,exist_ok=True)
    locks=[]
    for root in (OUT,Path("results/contextpollute_v17_d3_replace"),
                 Path("results/contextpollute_v18_all_routes"),Path("results/contextpollute_v19_wed_d5")):
        if root.exists():
            handle=(root/"queue.lock").open("a")
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(handle)
    log("START localization only, no generation",MODEL)
    load_data()
    if not (OUT/"input_audit.json").exists():
        cpu(HERE/"screen_data.py")
    cpu(HERE/"score_localization.py","--cached-only")
    if (OUT/"verified.json").is_file():
        cpu(HERE/"score_localization.py")
        log("COMPLETE previously verified localization")
        return
    tasks=[]
    if not WED.is_file():
        WED.parent.mkdir(parents=True,exist_ok=True)
        probe=[V3/"run_contextpollute_dual_gate_probe.py","--model",MODEL,"--data",VAL,
               "--out",WED.parent,"--receipt-feature-mode","domain_invariant","--n-folds",5,
               "--max-length",0,"--local-files-only"]
        tasks.append(("wed.val1121",GPU+probe,OUT/"logs/fit_wed.log",{}))
    if not (OUT/"r11_calibration.json").is_file():
        tasks.append(("r11.val80",GPU+[HERE/"locate.py","r11"],OUT/"logs/r11.log",{}))
    schedule(tasks)
    if not WED.is_file():
        raise FileNotFoundError(WED)
    tasks=[]
    for i in range(4):
        out=OUT/f"shards/locator.{i}.jsonl"
        if out.exists() and len(rows(out))==300:
            continue
        tasks.append((f"screen.{i}",GPU+[HERE/"locate.py","screen","--shard",i],OUT/f"logs/locator.{i}.log",{}))
    schedule(tasks)
    cpu(HERE/"score_localization.py")
    log("COMPLETE localization only. STOP.")


if __name__=="__main__":
    main()
