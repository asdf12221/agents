"""Qwen3-8B WED-v3 + D5. Run in the repository root."""
import fcntl
import argparse
import os
import sys
import subprocess as sp
import signal
import json
from pathlib import Path
from gpu_slots import schedule, log

D = Path(__file__).resolve().parent
ROOT = Path("results/contextpollute_v19_wed_d5")
PILOT = Path("logs/v19_checks/gpu")
V3 = Path("experiments/contextpollute_dual_gate_v3")
VAL = Path("third_party/Contextpollute/data/val.jsonl")
TEST = VAL.with_name("test_ood_600.jsonl")
MODEL = Path("models/Qwen3-8B")
BUNDLE = Path(os.environ.get("BUNDLE", ROOT/"probe/dual_gate_bundle.pt"))
MODES = ["vanilla", "wed_gate_soft_v", "wed_gate_d5_neg4096", "wed_gate_d5_replay"]
PY = sys.executable
GPU = [PY, "-u", "-c", 'import sys,torch,runpy; torch.cuda.set_per_process_memory_fraction(.90,0); sys.argv.pop(0); runpy.run_path(sys.argv[0],run_name="__main__")']


def cpu(*args):
    sp.run([PY, "-u", *map(str,args)],env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),check=True)


def probe():
    cpu(D/"validate_v19.py")
    log("PROBE",BUNDLE)
    if not BUNDLE.exists():
        if BUNDLE!=ROOT/"probe/dual_gate_bundle.pt":
            raise FileNotFoundError(BUNDLE)
        BUNDLE.parent.mkdir(exist_ok=True,parents=True)
        cmd=GPU+[V3/"run_contextpollute_dual_gate_probe.py","--model",MODEL,"--data",VAL,
                 "--out",BUNDLE.parent,"--receipt-feature-mode","domain_invariant","--n-folds",5,
                 "--max-length",0,"--local-files-only"]
        schedule([("v19.probe.val1121",cmd,ROOT/"logs/probe.log",{})])
    cpu(D/"validate_v19.py",ROOT,BUNDLE,0,0)
    log("PROBE VALIDATED",BUNDLE)


def ood(pilot):
    n,limit=(1,1) if pilot else (4,0)
    dest=(PILOT if pilot else ROOT)/"ood_qwen8b"
    (dest/"shards").mkdir(exist_ok=True,parents=True)
    log("OOD PILOT" if pilot else "OOD",dest)
    tasks=[]
    for i in range(n):
        out=dest/f"shards/ood600.shard{i}.jsonl"
        if out.is_file():
            existing=[json.loads(l) for l in out.read_text().splitlines() if l]
            if len(existing)==2*(limit or 600)//n:
                continue
        cmd=GPU+[D/"run_wed_locator_plus_d5.py","--data",TEST,"--model",MODEL,"--bundle",BUNDLE,
                 "--offload-base-kv","--resume","--num-shards",n,"--shard-idx",i,
                 "--max-samples",limit,"--out",out]
        tasks.append((f"v19.ood.{i}",cmd,dest/f"logs/shard{i}.log",{}))
    schedule(tasks)
    cpu(D/"validate_v19.py",dest,BUNDLE,n,limit)
    log("OOD VALIDATED",dest)


def bfcl(pilot):
    dest=PILOT if pilot else ROOT
    modes=["wed_gate_d5_replay"] if pilot else MODES
    tasks=[]
    for name in modes:
        arm=dest/"bfcl_multiturn_qwen8b"/name
        arm.mkdir(exist_ok=True,parents=True)
        if not (arm/"verified.json").is_file():
            tasks.append(("v19.bfcl."+name,["bash",D/"bfcl_round.sh", name],arm/"round.log",
                          {"BUNDLE":str(BUNDLE.resolve()),"OUT_BASE":str(dest.resolve()),
                           "QWEN8B_MODEL":str(MODEL),"BFCL_PILOT":str(int(pilot))}))
    schedule(tasks)
    for name in modes:
        cpu(D/"validate_bfcl.py",dest/"bfcl_multiturn_qwen8b"/name,int(pilot))
    log("BFCL VALIDATED",dest,modes)


def stop(*args):
    raise SystemExit(130)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("target",nargs="?",default="all_qwen8b",
                        choices=["probe_qwen8b","ood600_qwen8b","bfcl_mt_qwen8b","pilot","all_qwen8b"])
    target=parser.parse_args().target
    if not MODEL.is_dir() or not TEST.is_file():
        raise FileNotFoundError("Run from steering-agent with Qwen3-8B and OOD-600 installed")
    ROOT.mkdir(exist_ok=True,parents=True)
    owner=(ROOT/"queue.lock").open("a")
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",TOKENIZERS_PARALLELISM="false",
                      HF_HUB_OFFLINE="1",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    log("QUEUE",target)
    probe()
    if target in ("pilot","ood600_qwen8b","all_qwen8b"):
        ood(True)
        if target!="pilot":
            ood(False)
    if target in ("pilot","bfcl_mt_qwen8b","all_qwen8b"):
        bfcl(True)
        if target!="pilot":
            bfcl(False)
    log("COMPLETE",target)


if __name__=="__main__":
    main()
