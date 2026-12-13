"""Single leased GPU and one isolated BFCL_PROJECT_ROOT per arm. Launch via queue."""
from pathlib import Path
import json
import os
import signal
import subprocess as sp
import sys
import time
from urllib.request import build_opener, ProxyHandler
from gpu_slots import log, GPUS
from mt_deferred import pending
from mt_recovery import plan_categories
from mt_protocol import ARMS,BFCL_ID,CATS,HERE,MODEL,ROOT,WED,check_arm,digest,records,save

CAP=("import sys,torch,runpy;torch.cuda.set_per_process_memory_fraction(0.97,0);"
     "sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name='__main__')")


def stop(child):
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=30)
        except sp.TimeoutExpired:
            child.kill()
            child.wait()


def invoke(bfpy,dest,phase,options,server=None,server_log=None):
    action="evaluate" if phase=="evaluate" else "generate"
    cmd=[bfpy,HERE/"bfcl_local.py",action,"--model",BFCL_ID]+options
    if server is not None:
        cmd+=["--num-threads","1"]
    log(phase,options)
    with (dest/"logs"/(phase+".log")).open("ab") as f:
        child=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT)
        try:
            while child.poll() is None:
                if server is not None and (server.poll() is not None or b"Traceback (most recent call last)" in server_log.read_bytes()):
                    raise RuntimeError("Inspect local server log before resuming")
                time.sleep(2)
            if child.returncode:
                raise sp.CalledProcessError(child.returncode,cmd)
            if server is not None and (server.poll() is not None or b"Traceback (most recent call last)" in server_log.read_bytes()):
                raise RuntimeError("Server failed during generation")
        finally:
            stop(child)


def run(mode):
    if mode not in ARMS:
        raise ValueError(mode)
    g=os.environ["GPU_IDS"]
    port=os.environ["BFCL_BASE_PORT"]
    if g not in tuple(map(str,GPUS)) or os.environ["CUDA_VISIBLE_DEVICES"]!=g or int(port)!=18280+int(g):
        raise ValueError("Missing GPU lease configuration")
    bfpy=os.environ["BFCL_PYTHON"]
    dest=(ROOT/mode).resolve()
    (dest/"logs").mkdir(exist_ok=True,parents=True)
    if (dest/".env").exists():
        raise ValueError("Unexpected BFCL .env")
    url="http://127.0.0.1:"+port
    os.environ.update(OPENAI_BASE_URL=url+"/v1",BFCL_PROJECT_ROOT=str(dest))
    if mode!="vanilla" and digest(WED)!=json.loads((ROOT/"probe.json").read_text())["sha256"]:
        raise ValueError("Gate bundle changed since queue entry")
    counts={cat:len(records(dest,cat)) for cat in CATS}
    log(mode,"existing IDs",counts,"exclusive GPU allocator cap 0.97")
    hold=os.environ.get("BFCL_V19_HOLD_LONG")=="1"
    selected=pending(counts,hold)
    if selected:
        path=dest/"logs"/("server."+str(time.time_ns())+".log")
        cmd=[sys.executable,"-u","-c",CAP,HERE/"serve_v19_wed_d5_bfcl_mt.py",
             "--host","127.0.0.1","--port",port,"--model",MODEL,"--mode",mode,
             "--offload-base-kv","--max-new-tokens","256","--trace-log",dest/"trace.jsonl"]
        if mode!="vanilla":
            cmd+=["--bundle",WED]
        opener=build_opener(ProxyHandler({}))
        with path.open("wb") as log_file:
            server=sp.Popen(cmd,stdout=log_file,stderr=sp.STDOUT)
            try:
                for _ in range(180):
                    if server.poll() is not None:
                        raise RuntimeError("Model server exited: "+str(path))
                    if b"Serving " in path.read_bytes():
                        with opener.open(url+"/health",timeout=5) as r:
                            if json.load(r)["status"]=="ok":
                                break
                    time.sleep(2)
                else:
                    raise TimeoutError("Model startup")
                # Check one real dialog per missing category. The full pass reuses its ID.
                subset={c:[c+"_0"] for c in CATS if counts[c]==0}
                if subset:
                    save(dest/"test_case_ids_to_generate.json",subset)
                    invoke(bfpy,dest,"first",["--run-ids"],server,path)
                    for cat in subset:
                        if [x["id"] for x in records(dest,cat)]!=subset[cat]:
                            raise RuntimeError("Missing first ID in "+cat)
                    log(mode,"first official cases OK",list(subset))
                remaining=[c for c in plan_categories(dest) if c in selected]
                log(mode,"independent official categories remaining",remaining)
                for cat in remaining:
                    invoke(bfpy,dest,"generate",["--test-category",cat],server,path)
                    if len(records(dest,cat))!=200:
                        raise RuntimeError("Incomplete generation: "+cat)
                    log(mode,"complete generation",cat,200)
            finally:
                stop(server)
    if hold:
        if pending({cat:len(records(dest,cat)) for cat in CATS},True):
            raise RuntimeError("Independent categories incomplete")
        log(mode,"long_context held, full evaluation pending")
        return
    for cat in CATS:
        if len(records(dest,cat))!=200:
            raise RuntimeError("Incomplete generation: "+cat)
    invoke(bfpy,dest,"evaluate",["--test-category",",".join(CATS)])
    report=check_arm(dest,mode)
    log(mode,"official",report["correct"],"/ 800")


def shutdown(sig,frame):
    raise SystemExit(128+sig)


if __name__=="__main__":
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,shutdown)
    run(sys.argv[1])
