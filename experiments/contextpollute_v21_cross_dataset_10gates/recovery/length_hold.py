"""Preserve frozen Qwen4B results on a native-length stop and run independent Hermes arms."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import signal
import subprocess as sp
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint_config import (ROOT, HERE, V20, V19, DATA, MODELS, LIMIT, CATS, RULE,
                          order_digest, ordered, digest, rows, save)
from gpu_slots import schedule, log, GPUS, MAX_WORKERS
from audit_mt import count_requests, check_arm, summarize
from mt_protocol import check_category, locate, records
from mt_report import B, SEED, paired
from selection import shortlist
from run_joint_mt import registry

REPORT = ROOT/"length_hold"
PRIMARY, LONG = CATS
TAG = "qwen4b"
BF = os.environ["BFCL_PYTHON"]


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def protocol():
    files = [DATA,*sorted(HERE.glob("*.py")),V20/"kv_geometry_core.py",V20/"suite_config.py",
             V20/"run_v20_nod3_eval.py",V20/"serve_v20_bfcl_mt.py",V19/"mt_protocol.py",V19/"mt_report.py"]
    require(GPUS==(0,1,2,3) and MAX_WORKERS==4, "unexpected GPU pool")
    ordered(rows(DATA))
    require(read(ROOT/"protocol.json")==dict(models=MODELS,n_methods=29,limit=LIMIT,n_shards=4,
            hashes={p.name:digest(p) for p in files},early_stop=RULE,order_sha256=order_digest()),
            "frozen protocol changed")
    plans = read(ROOT/"selection.json")
    for tag in MODELS:
        p = ROOT/tag/"ood/verified.json"
        rep = read(p)
        require(plans[tag]==dict(**shortlist(rep),verified_sha256=digest(p),scores=rep["n_scores"])
                and rep["order_sha256"]==order_digest() and rep["tag"]==tag,"selection changed")
        require(all(digest(p.parent/n)==sha for n,sha in rep["source_shards"].items()),"OOD shards changed")
    meta = json.loads(sp.check_output([BF,HERE/"prepare_mt.py"],text=True))
    require(read(ROOT/"bfcl_protocol.json")==dict(official=meta,selection_sha256=digest(ROOT/"selection.json"),
            models=MODELS,max_new_tokens=LIMIT),"BFCL protocol changed")
    require(read(Path(MODELS[TAG])/"config.json")["max_position_embeddings"]==40960,"changed window")
    return plans,meta


def length_error(dest):
    logs = sorted((dest/"logs").glob("server.*.log"))
    return bool(logs and "ValueError: Invalid BFCL input length" in logs[-1].read_text(errors="replace"))


def clean_copy(raw):
    lines = raw.splitlines(keepends=True)
    require(raw.endswith(b"\n"),"partial result line")
    records_ = [json.loads(s) for s in lines]
    bad = [i for i,x in enumerate(records_) if not isinstance(x.get("result"),list)
           or "Error during inference:" in str(x["result"])]
    if bad:
        r = records_[-1]
        require(len(lines)>1 and bad==[len(lines)-1] and r["id"]==f"{LONG}_{len(lines)-1}"
                and str(r["result"]).startswith("Error during inference: Connection error."),
                "unrecognized failure, keeping file unchanged")
        return b"".join(lines[:-1]),r["id"]
    return raw,None


def snapshot(src,arm,dest):
    require(length_error(src),"no native length error")
    base = locate(src,PRIMARY,"result")
    long = locate(src,LONG,"result")
    original = long.read_bytes()
    clean,failed = clean_copy(original)
    for path,contents in ((base,base.read_bytes()),(long,clean)):
        target = dest/path.relative_to(src)
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(contents)
    shutil.copyfile(src/"trace.jsonl",dest/"trace.jsonl")
    br,lr = [records(dest,c) for c in CATS]
    require(len(br)==200 and 0<len(lr)<200 and all(x["id"]==f"{LONG}_{i}" for i,x in enumerate(lr)),
            "not a complete base and contiguous long prefix")
    stats = count_requests(dest,arm)
    meta = dict(base=200,long_valid=len(lr),held=f"{LONG}_{len(lr)}",transport_error=failed,
                trace_sha256=digest(dest/"trace.jsonl"),counts=stats,
                original_sha256=digest(long),valid_sha256=digest(locate(dest,LONG,"result")))
    require(long.read_bytes()==original and digest(src/"trace.jsonl")==meta["trace_sha256"],"worker still writing")
    return meta,original,clean


def archive(src,meta,original,clean):
    # Only while holding queue.lock and with all v21 workers gone.
    path = locate(src,LONG,"result")
    if original == clean:
        return
    out = src/"logs/recovery"/meta["original_sha256"]
    out.mkdir(parents=True,exist_ok=True)
    backup = out/"original.jsonl"
    if not backup.exists():
        backup.write_bytes(original)
    require(backup.read_bytes()==original==path.read_bytes(),"backup or original changed")
    save(out/"audit.json",meta)
    tmp = out/"committed.jsonl"
    tmp.write_bytes(clean)
    require(digest(tmp)==meta["valid_sha256"],"copy verification")
    tmp.replace(path)
    require(count_requests(src,src.name)==meta["counts"],"trace changed")


def audit(plans,apply=False):
    REPORT.mkdir(exist_ok=True)
    report = dict(status="base_only",model=TAG,window=40960,
                  protocol_sha256=digest(ROOT/"bfcl_protocol.json"),arms={},vs_vanilla={},
                  bootstrap=B,seed=SEED)
    idx = np.random.default_rng(SEED).integers(0,200,size=(B,200))
    for arm in plans[TAG]["arms"]:
        src = ROOT/TAG/"bfcl"/arm
        if not length_error(src):
            log("NO HOLD",arm)
            continue
        with tempfile.TemporaryDirectory(dir=REPORT) as tmp:
            dest = Path(tmp).resolve()
            meta,orig,valid = snapshot(src,arm,dest)
            env = dict(os.environ,CUDA_VISIBLE_DEVICES="",BFCL_PROJECT_ROOT=str(dest),
                       OPENAI_BASE_URL="http://127.0.0.1:18280/v1")
            with (REPORT/(arm+".evaluate.log")).open("ab") as out:
                sp.run([BF,HERE/"bfcl_joint.py","evaluate","--model",registry(TAG),"--test-category",PRIMARY],
                       env=env,stdout=out,stderr=sp.STDOUT,check=True)
            base,fail = check_category(dest,PRIMARY)
            require(base["result_sha256"]==digest(locate(src,PRIMARY,"result")),"base changed")
            binary = np.array([int(f"{PRIMARY}_{i}" not in fail) for i in range(200)])
            if arm=="vanilla":
                baseline = binary
            else:
                report["vs_vanilla"][arm] = paired(binary-baseline,idx)
            report["arms"][arm] = dict(**meta,base_grade=base)
            if apply:
                archive(src,meta,orig,valid)
            log("OFFICIAL BASE",arm,base["correct"],"/200","long valid",meta["long_valid"],
                "held",meta["held"],"transport",meta["transport_error"])
    require("vanilla" in report["arms"],"no confirmed baseline hold")
    save(REPORT/("base_scores.json" if apply else "snapshot.json"),report)
    return report


def idle():
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if p.stat().st_uid!=os.getuid() or (p/"cwd").resolve()!=Path.cwd():
                continue
            args=(p/"cmdline").read_bytes().decode(errors="replace").split("\0")
        except (ProcessLookupError,FileNotFoundError,PermissionError):
            continue
        for a in args:
            if Path(a).name in ("run_joint_mt.py","bfcl_joint.py","serve_v21_gates_mt.py","queue_joint.py") and HERE.name in a:
                raise RuntimeError("v21 worker still exists "+p.name)


def resume():
    with (ROOT/"resume.lock").open("a") as waiter,(ROOT/"queue.lock").open("a") as lock:
        fcntl.flock(waiter,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log("WAIT current v21 queue.lock before independent Hermes work, no GPU requested")
        fcntl.flock(lock,fcntl.LOCK_EX)
        idle()
        plans,meta = protocol()
        require(read(REPORT/"snapshot.json")["protocol_sha256"]==digest(ROOT/"bfcl_protocol.json"),
                "missing initial hold audit")
        held = audit(plans,apply=True)
        log("HOLD Qwen4B",list(held["arms"]),"no long-context retries")
        tag = "hermes8b"
        tasks = []
        arms = plans[tag]["arms"]
        for arm in arms:
            dst = ROOT/tag/"bfcl"/arm
            if (dst/"verified.json").exists():
                check_arm(dst,arm)
                continue
            require(not length_error(dst),"Hermes native limit reached, inspect before restart")
            for cat in CATS:
                records(dst,cat)
            tasks.append(("joint.bfcl."+tag+"."+arm,[sys.executable,"-u",HERE/"run_joint_mt.py",tag,arm],
                          dst/"logs/arm.log",{}))
        schedule(tasks)
        summarize(tag,arms,meta)
        log("COMPLETE Hermes only",400*len(arms),"official BFCL dialogs, Qwen4B on hold")


def shutdown(sig,frame):
    raise SystemExit(128+sig)


if __name__=="__main__":
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,shutdown)
    if sys.argv[1:]==["audit"]:
        audit(protocol()[0])
    elif sys.argv[1:]==["resume"]:
        resume()
    else:
        raise SystemExit("audit | resume")
