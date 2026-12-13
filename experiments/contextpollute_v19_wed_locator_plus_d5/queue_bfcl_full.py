"""Independent Qwen3-8B BFCL queue, with one shared lease per GPU on node01."""
import argparse
import fcntl
import os
import signal
import subprocess as sp
import sys
import time
from gpu_slots import log,schedule
from mt_recovery import check_idle, reconcile
from mt_deferred import pending, grade_ready
from mt_inputs import confirm_wed,prepare
from mt_protocol import ARMS,CATS,HERE,ROOT,WED,check_arm,records


def stop(signum,frame):
    raise SystemExit(128+signum)


def dispatch(modes):
    todo=[]
    for mode in modes:
        root=ROOT/mode
        if (root/"verified.json").exists():
            check_arm(root,mode)
            log("REUSE",mode,"800 graded")
            continue
        counts={c:len(records(root,c)) for c in CATS}
        hold=os.environ.get("BFCL_V19_HOLD_LONG")=="1"
        if hold and not pending(counts,hold):
            log("HOLD",mode,"all independent categories already generated")
            continue
        existing=sum(counts.values())
        log("PENDING",mode,existing,"/ 800")
        todo.append((mode,[sys.executable,"-u",HERE/"run_mt_arm.py",mode],root/"logs/arm.log",{}))
    schedule(todo)


def lane(which):
    if which=="vanilla":
        dispatch(ARMS[:1])
    elif which=="wed":
        # Probe training belongs exclusively to the localization queue.
        heartbeat=-1e9
        while True:
            if WED.is_file() and WED.stat().st_size>0:
                stamp=WED.stat().st_mtime_ns
                time.sleep(5)
                if WED.exists() and WED.stat().st_mtime_ns==stamp:
                    break
            if time.monotonic()-heartbeat>=300:
                log("WAIT shared val1121 gate",WED)
                heartbeat=time.monotonic()
            time.sleep(2)
        confirm_wed()
        log("VERIFIED shared val1121 gate")
        dispatch(ARMS[1:])
    else:
        raise ValueError(which)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true",help="CPU-only audit of official data, model files and configuration")
    ap.add_argument("--wait-resume",action="store_true",help="Wait for the existing queue to release all workers before resuming")
    ap.add_argument("--hold-long-context",action="store_true",
                    help="Resume only independent categories, leave the long subset pending and withhold the full score")
    args=ap.parse_args()
    os.environ["BFCL_V19_HOLD_LONG"]="1" if args.hold_long_context else "0"
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1")
    for sig in (signal.SIGHUP,signal.SIGTERM):
        signal.signal(sig,stop)
    if args.check:
        protocol=prepare(os.environ["BFCL_PYTHON"],write=False)
        log("CHECK",protocol["model"],protocol["bfcl_eval"],{c:i["n"] for c,i in protocol["data"].items()},list(ARMS))
        return
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/"resume.lock").open("a") as waiter, (ROOT/"queue.lock").open("a") as lock:
        if args.wait_resume:
            fcntl.flock(waiter,fcntl.LOCK_EX|fcntl.LOCK_NB)
            log("WAIT exclusive BFCL queue.lock, no GPU requested")
        fcntl.flock(lock,fcntl.LOCK_EX | (0 if args.wait_resume else fcntl.LOCK_NB))
        check_idle()
        log("START BFCL V4 Multi-Turn",list(ARMS),"4 x 200 per arm")
        prepare(os.environ["BFCL_PYTHON"])
        for mode in ARMS:
            log("TRACE AUDIT",mode,reconcile(ROOT/mode,mode,apply=True))
        processes={}
        failed=[]
        try:
            for which in ("vanilla","wed"):
                cmd=[sys.executable,"-u","-c",
                     "import sys; sys.path.insert(0,sys.argv[1]); from queue_bfcl_full import run_lane; run_lane(sys.argv[2])",
                     HERE,which]
                processes[which]=sp.Popen(cmd,pass_fds=(lock.fileno(),))
            while processes:
                for which,p in list(processes.items()):
                    if p.poll() is None:
                        continue
                    del processes[which]
                    log("LANE",which,"rc",p.returncode)
                    if p.returncode:
                        failed.append(which)
                if processes:
                    time.sleep(8)
        finally:
            for p in processes.values():
                if p.poll() is None:
                    p.terminate()
            for p in processes.values():
                p.wait()
        if failed:
            raise RuntimeError("Inspect BFCL lanes before resuming: "+str(failed))
        if args.hold_long_context:
            check_idle()
            grade_ready()
            return
        for mode in ARMS:
            audit=reconcile(ROOT/mode,mode)
            if audit["dialogs"]!=800 or audit["excluded"]:
                raise ValueError("Trace audit failed: "+mode+" "+str(audit))
        sp.run([sys.executable,"-u",HERE/"mt_report.py"],check=True)
        log("COMPLETE 3200 official BFCL dialogs")


def run_lane(which):
    for sig in (signal.SIGHUP,signal.SIGTERM):
        signal.signal(sig,stop)
    lane(which)


if __name__=="__main__":
    main()
